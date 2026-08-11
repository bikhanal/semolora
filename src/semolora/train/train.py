import argparse
import os
import random
import json
import numpy as np
import torch
import torch.nn.functional as F
from unsloth import FastVisionModel, is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator
from peft import PeftModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from PIL import Image
from transformers import set_seed
from safetensors.torch import load_file

from semolora.prompts import (
    COMPOSITION_EXPERT_PROMPT,
    LIGHTING_EXPERT_PROMPT,
    TECHNICAL_EXPERT_PROMPT,
    SHARED_EXPERT_PROMPT,
    COMBINED_EXPERT_PROMPT
)

PROMPT_MAP = {
    "composition": COMPOSITION_EXPERT_PROMPT,
    "lighting": LIGHTING_EXPERT_PROMPT,
    "technical": TECHNICAL_EXPERT_PROMPT,
    "shared": SHARED_EXPERT_PROMPT,
    "combined": COMBINED_EXPERT_PROMPT,
}


# ==========================================
# 1. ORTHOGONAL TRAINER & HELPER
# ==========================================
def load_reference_adapters(directories):
    """
    Loads previously trained LoRA adapters and pre-computes their ΔW (flattened).
    Returns: { layer_base_name: [flattened_delta_w_1, flattened_delta_w_2, ...] }
    """
    reference_deltas = {}

    for directory in directories:
        print(f"   Loading reference adapter from {directory}...")
        safetensors_path = os.path.join(directory, "adapter_model.safetensors")
        bin_path = os.path.join(directory, "adapter_model.bin")

        if os.path.exists(safetensors_path):
            state_dict = load_file(safetensors_path)
        elif os.path.exists(bin_path):
            state_dict = torch.load(bin_path, map_location="cpu")
        else:
            print(f"   Could not find weights in {directory}. Skipping.")
            continue

        # Group by layer
        layer_keys = set([k.replace(".lora_A.weight", "").replace(".lora_B.weight", "")
                          for k in state_dict.keys() if "lora_" in k])

        for layer in layer_keys:
            key_A = f"{layer}.lora_A.weight"
            key_B = f"{layer}.lora_B.weight"

            if key_A in state_dict and key_B in state_dict:
                # Calculate ΔW = B @ A and flatten
                A = state_dict[key_A].float()
                B = state_dict[key_B].float()
                delta_w = (B @ A).flatten().cpu()  # Keep on CPU to save VRAM

                if layer not in reference_deltas:
                    reference_deltas[layer] = []
                reference_deltas[layer].append(delta_w)

    return reference_deltas


class OrthogonalSFTTrainer(SFTTrainer):
    """SFTTrainer that optionally penalises overlap with previously trained experts.

    With no reference adapters (or ortho_weight == 0) it behaves exactly like SFTTrainer.
    """

    def __init__(self, *args, reference_adapters=None, ortho_weight=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_adapters = reference_adapters
        self.ortho_weight = ortho_weight

    # Added **kwargs to absorb new arguments like 'num_items_in_batch'
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):

        # 1. Standard task loss (Delegate to parent class to handle HF's internal logic safely)
        base_result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        loss = base_result[0] if return_outputs else base_result
        outputs = base_result[1] if return_outputs else None

        # 2. Orthogonality Penalty
        if self.ortho_weight > 0 and self.reference_adapters:
            penalty = 0.0
            num_comparisons = 0

            for name, param in model.named_parameters():
                if "lora_B" in name and param.requires_grad:
                    layer_base_name = name.replace(".lora_B.weight", "")

                    if layer_base_name in self.reference_adapters:
                        # Get current A and B
                        weight_A = model.get_parameter(f"{layer_base_name}.lora_A.weight")
                        weight_B = param

                        # Reconstruct current ΔW
                        current_delta_w = (weight_B @ weight_A).flatten()

                        # Compare against all references for this layer
                        for ref_delta_w in self.reference_adapters[layer_base_name]:
                            # Move reference to GPU just for the calculation
                            ref_delta_w = ref_delta_w.to(current_delta_w.device, dtype=current_delta_w.dtype)

                            # Calculate absolute cosine similarity
                            sim = torch.abs(F.cosine_similarity(current_delta_w, ref_delta_w, dim=0))
                            penalty += sim
                            num_comparisons += 1

            if num_comparisons > 0:
                # Average penalty, multiply by lambda, and add to the base loss
                loss = loss + self.ortho_weight * (penalty / num_comparisons)

        return (loss, outputs) if return_outputs else loss


# ==========================================
# 2. STANDARD SETUP FUNCTIONS
# ==========================================
def set_reproducibility(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_formatting_transform(critique_type):
    prompt = PROMPT_MAP.get(critique_type)
    if not prompt:
        raise ValueError(f"Unknown critique type: {critique_type}")

    def transform(examples):
        batch_messages = []
        for image_path, text in zip(examples["image"], examples["text"]):
            try:
                image = Image.open(image_path).convert("RGB")
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": text}
                        ]
                    }
                ]
                batch_messages.append(conversation)
            except Exception as e:
                print(f"Error loading {image_path}: {e}")
                batch_messages.append(None)
        return {"messages": batch_messages}
    return transform


# ==========================================
# 3. MAIN TRAINING LOOP
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3-VL experts, optionally with orthogonal regularization"
    )
    # Data
    parser.add_argument("--train_file", type=str, required=True, help="Path to training .jsonl")
    parser.add_argument("--val_file", type=str, required=True, help="Path to validation .jsonl")
    parser.add_argument("--critique_type", type=str, required=True, choices=sorted(PROMPT_MAP.keys()),
                        help="Which expert prompt to train against")
    parser.add_argument("--output_dir", type=str, default="output/checkpoints", help="Where to save the model")
    parser.add_argument("--save_name", type=str, default=None,
                        help="Adapter folder name (default: qwen3_vl_lora_<critique_type>)")
    parser.add_argument("--num_train_samples", type=int, default=None,
                        help="Number of training samples to use (default: all)")
    parser.add_argument("--num_val_samples", type=int, default=None,
                        help="Number of validation samples to use (default: all)")

    # Adapters
    parser.add_argument("--shared_adapter_path", type=str, default=None,
                        help="Merge this adapter into the base model before training the new one")
    parser.add_argument("--reference_adapter_dirs", type=str, nargs='+', default=None,
                        help="Paths to previously trained experts to push away from")
    parser.add_argument("--ortho_weight", type=float, default=0.1,
                        help="Strength of the orthogonality penalty (only used with --reference_adapter_dirs)")

    # LoRA / optimisation
    parser.add_argument("--rank", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=3, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per device")
    parser.add_argument("--max_seq_length", type=int, default=None,
                        help="Max sequence length passed to the trainer (default: trainer default)")
    parser.add_argument("--eval_steps", type=int, default=500, help="Eval + checkpoint interval in steps")
    parser.add_argument("--seed", type=int, default=3407, help="Random seed for reproducibility")

    return parser.parse_args()


def main():
    args = parse_args()
    set_reproducibility(args.seed)

    output_dir = os.path.join(args.output_dir, f"{args.critique_type}")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Construct Split Strings Dynamically
    train_split = f"train[:{args.num_train_samples}]" if args.num_train_samples else "train"
    val_split = f"train[:{args.num_val_samples}]" if args.num_val_samples else "train"

    print(f"   Loading Datasets...")
    print(f"   Train File: {args.train_file} (Taking: {train_split})")
    print(f"   Val File:   {args.val_file} (Taking: {val_split})")

    # 2. Load Datasets
    train_dataset = load_dataset("json", data_files=args.train_file, split=train_split)
    val_dataset = load_dataset("json", data_files=args.val_file, split=val_split)

    # 3. Apply Transforms
    transform_func = get_formatting_transform(args.critique_type)
    train_dataset.set_transform(transform_func)
    val_dataset.set_transform(transform_func)

    print(f"   Final Dataset Sizes: Train={len(train_dataset)}, Val={len(val_dataset)}")

    # 4. Load Base Model
    print("Loading Qwen3-VL-8B Base...")
    model, tokenizer = FastVisionModel.from_pretrained(
        "unsloth/Qwen3-VL-8B-Instruct",
        load_in_4bit=False,
        use_gradient_checkpointing=True,
    )

    # 5. Optionally merge a previously trained shared adapter
    if args.shared_adapter_path:
        print(f"  Merging Shared Adapter from: {args.shared_adapter_path}")
        model = PeftModel.from_pretrained(model, args.shared_adapter_path)
        model = model.merge_and_unload()
        print("  Shared Adapter merged!")

    # 6. Load References for Orthogonality Penalty
    reference_adapters = None
    if args.reference_adapter_dirs:
        print(f"Loading Reference Adapters for Orthogonality Penalty...")
        reference_adapters = load_reference_adapters(args.reference_adapter_dirs)
        print(f"Loaded references across {len(reference_adapters)} layers.")

    # 7. Init NEW LoRA
    print(f"Initializing NEW LoRA adapter for: {args.critique_type} (rank={args.rank}, epochs={args.epochs})")
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    # 8. Configure Trainer
    fast_vision_collator = UnslothVisionDataCollator(model, tokenizer)

    trainer_kwargs = {}
    if args.max_seq_length:
        trainer_kwargs["max_seq_length"] = args.max_seq_length

    trainer = OrthogonalSFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=fast_vision_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        reference_adapters=reference_adapters,
        ortho_weight=args.ortho_weight,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            max_steps=-1,
            learning_rate=args.learning_rate,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=args.seed,
            data_seed=args.seed,
            output_dir=output_dir,
            report_to="none",
            remove_unused_columns=False,
            dataloader_num_workers=4,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),

            # Validation
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            save_strategy="steps",
            save_steps=args.eval_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
        ),
        **trainer_kwargs,
    )

    print("Starting training...")
    trainer_stats = trainer.train()

    save_name = args.save_name or f"qwen3_vl_lora_{args.critique_type}"
    save_path = os.path.join(output_dir, save_name)
    print(f"Saving final model to {save_path}")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    # Save training statistics to a JSON file
    stats_path = os.path.join(output_dir, f"trainer_stats_{args.critique_type}.json")
    print(f"Saving training statistics to {stats_path}")
    with open(stats_path, 'w') as f:
        # Convert trainer_stats to a serializable format
        stats_dict = {
            "global_step": trainer_stats.global_step,
            "training_loss": trainer_stats.training_loss,
            "metrics": trainer_stats.metrics,
        }
        json.dump(stats_dict, f, indent=2)

    print(f"Training complete! Model and stats saved to {output_dir}")


if __name__ == "__main__":
    main()
