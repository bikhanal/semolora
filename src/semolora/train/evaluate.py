import argparse
import os
import json
import time
import contextlib
import torch
from tqdm import tqdm
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel
from transformers import set_seed

from semolora.prompts import (
    COMPOSITION_EXPERT_PROMPT,
    LIGHTING_EXPERT_PROMPT,
    TECHNICAL_EXPERT_PROMPT,
    SHARED_EXPERT_PROMPT,
)

PROMPT_MAP = {
    "composition": COMPOSITION_EXPERT_PROMPT,
    "lighting": LIGHTING_EXPERT_PROMPT,
    "technical": TECHNICAL_EXPERT_PROMPT,
    "shared": SHARED_EXPERT_PROMPT,
}

EXPERT_NAMES = ["composition", "lighting", "technical"]


def set_reproducibility(seed):
    """Sets seed for reproducible inference results."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def get_prompt_for_type(critique_type):
    return PROMPT_MAP.get(critique_type, SHARED_EXPERT_PROMPT)


# ==========================================
# 1. MODEL LOADING
# ==========================================
def load_base_model(args):
    """Loads the raw Qwen3-VL base model, preferring Flash Attention 2."""
    print("1. Loading Qwen3-VL-8B Base on Multiple GPUs...")
    common = dict(
        load_in_4bit=False,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    try:
        model, tokenizer = FastVisionModel.from_pretrained(
            "unsloth/Qwen3-VL-8B-Instruct",
            attn_implementation="flash_attention_2",
            **common,
        )
        print("   Loaded with Flash Attention 2")
    except Exception as e:
        print(f"   Flash Attention 2 not available, using default: {e}")
        model, tokenizer = FastVisionModel.from_pretrained(
            "unsloth/Qwen3-VL-8B-Instruct",
            **common,
        )

    # Optionally constrain the processor to prevent O(N^2) token explosion
    if args.min_image_tokens:
        tokenizer.image_processor.min_pixels = args.min_image_tokens * 28 * 28
    if args.max_image_tokens:
        tokenizer.image_processor.max_pixels = args.max_image_tokens * 28 * 28

    FastVisionModel.for_inference(model)
    return model, tokenizer


def setup_base(model, args):
    """No adapters at all. Every sample runs on the raw base model."""
    print("2. Running in BASE mode (no adapters).")
    return model, lambda critique_type: None


def setup_combined(model, args):
    """A single adapter trained on all critique types."""
    adapter_path = args.adapter_path or os.path.join(
        args.checkpoint_dir, "combined", "qwen3_vl_lora_combined"
    )
    print(f"2. Loading Combined Adapter: {adapter_path}")
    # Wrapping as a PeftModel also gives access to .add_weighted_adapter()
    model = PeftModel.from_pretrained(model, adapter_path, adapter_name="combined")
    print("   Combined adapter loaded. Model is now a PeftModel.")
    return model, lambda critique_type: "combined"


def setup_experts(model, args):
    """Shared + per-type experts, blended with add_weighted_adapter.

    Default path keeps BOTH adapters live and combines them per critique type:
        adapters=["shared", expert], weights=[shared_weight, expert_weight]

    With --merge_shared the shared adapter is instead baked into the base model
    and only the expert is weighted, since shared is then implicitly at 1.0.
    """
    adapters = {
        name: os.path.join(args.checkpoint_dir, name, f"qwen3_vl_lora_{name}")
        for name in ["shared"] + EXPERT_NAMES
    }
    if args.shared_adapter_path:
        adapters["shared"] = args.shared_adapter_path

    # A. Shared adapter: either merged into the base, or kept as a live adapter
    if args.merge_shared:
        print(f"2. Merging Shared Adapter: {adapters['shared']}")
        model = PeftModel.from_pretrained(model, adapters["shared"])
        model = model.merge_and_unload()
        print("   Shared adapter baked into base model.")
    else:
        print(f"2. Loading Shared Adapter: {adapters['shared']}")
        model = PeftModel.from_pretrained(model, adapters["shared"], adapter_name="shared")
        print("   Shared adapter loaded. Model is now a PeftModel.")

    # B. Load the specialised adapters on top
    print("3. Loading Expert Adapters...")
    loaded_experts = []
    for name in EXPERT_NAMES:
        print(f"   - Loading {name}...")
        try:
            model.load_adapter(adapters[name], adapter_name=name)
            loaded_experts.append(name)
            print(f"   {name} adapter loaded")
        except Exception as e:
            print(f"   Could not load {name} (File missing?): {e}")

    # C. Pre-compute the weighted combinations
    print("4. Pre-computing Weighted Combinations...")
    weighted_adapter_names = {}
    combine_kwargs = {}
    if args.combination_type in ("ties", "dare_ties", "dare_linear"):
        combine_kwargs["density"] = args.density

    for expert in loaded_experts:
        combo_name = f"weighted_{expert}"
        # When shared is merged it is already at weight 1.0 inside the base,
        # so only the expert takes part in the combination.
        if args.merge_shared:
            combo_adapters, combo_weights = [expert], [args.expert_weight]
        else:
            combo_adapters = ["shared", expert]
            combo_weights = [args.shared_weight, args.expert_weight]
        try:
            model.add_weighted_adapter(
                adapters=combo_adapters,
                weights=combo_weights,
                adapter_name=combo_name,
                combination_type=args.combination_type,
                **combine_kwargs,
            )
            weighted_adapter_names[expert] = combo_name
            print(f"   Created combination: {combo_name} "
                  f"({list(zip(combo_adapters, combo_weights))}, {args.combination_type})")
        except Exception as e:
            print(f"   Failed to combine {expert}: {e}")

    print(f"   Created {len(weighted_adapter_names)} weighted adapter combinations")

    def resolve(critique_type):
        if critique_type in weighted_adapter_names:
            return weighted_adapter_names[critique_type]
        if critique_type != "shared":
            print(f"   Expert '{critique_type}' not available, using shared only")
        # A merged shared adapter has no adapter name left to select.
        return None if args.merge_shared else "shared"

    # Set initial state
    if not args.merge_shared:
        model.set_adapter("shared")
        print("   Initial state: Only 'shared' adapter active")

    return model, resolve


SETUP_FUNCS = {
    "base": setup_base,
    "combined": setup_combined,
    "experts": setup_experts,
}


# ==========================================
# 2. INFERENCE
# ==========================================
def generate(model, tokenizer, image, prompt_text, args):
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text}
        ]}
    ]

    input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    inputs = tokenizer(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)

    do_sample = args.temperature > 0

    with torch.no_grad():
        output = model.generate(
            **inputs,
            use_cache=True,
            temperature=args.temperature if do_sample else 1.0,
            do_sample=do_sample,
            top_p=0.9 if do_sample else 1.0,
            max_new_tokens=args.max_new_tokens,
        )

    prediction = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # Clear CUDA cache
    del inputs, output
    torch.cuda.empty_cache()
    return prediction


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL, with or without expert adapters")
    parser.add_argument("--mode", type=str, default="experts", choices=sorted(SETUP_FUNCS.keys()),
                        help="base: raw model, no adapters | combined: one all-in-one adapter | "
                             "experts: shared + per-type experts blended with add_weighted_adapter")
    parser.add_argument("--test_file", type=str, required=True, help="Path to test.jsonl")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Where to save results (default: evaluation_results_<mode>.jsonl)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Only evaluate the first N samples (default: all)")

    # Adapters
    parser.add_argument("--checkpoint_dir", type=str, default="output",
                        help="Folder containing the expert subfolders")
    parser.add_argument("--adapter_path", type=str, default=None,
                        help="combined mode: explicit adapter path, overriding --checkpoint_dir")
    parser.add_argument("--shared_adapter_path", type=str, default=None,
                        help="experts mode: explicit shared adapter path, overriding --checkpoint_dir")
    parser.add_argument("--shared_weight", type=float, default=0.5,
                        help="experts mode: weight for the shared adapter in the combination")
    parser.add_argument("--expert_weight", type=float, default=1.5,
                        help="experts mode: weight for the expert adapter in the combination")
    parser.add_argument("--merge_shared", action="store_true",
                        help="experts mode: bake shared into the base instead of weighting it "
                             "(only --expert_weight then applies)")
    parser.add_argument("--combination_type", type=str, default="cat",
                        choices=["linear", "ties", "dare_ties", "dare_linear", "cat", "svd"],
                        help="experts mode: method for combining adapters")
    parser.add_argument("--density", type=float, default=0.2,
                        help="experts mode: density for TIES/DARE combination types")

    # Generation
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Generation temperature (0.0 for deterministic)")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Maximum tokens to generate")
    parser.add_argument("--min_image_tokens", type=int, default=None,
                        help="Lower bound on visual tokens per image (multiplied by 28*28 pixels)")
    parser.add_argument("--max_image_tokens", type=int, default=None,
                        help="Upper bound on visual tokens per image (multiplied by 28*28 pixels)")

    return parser.parse_args()


def main():
    args = parse_args()
    start_time = time.time()
    set_reproducibility(args.seed)

    # ==========================================
    # 3. MODEL LOADING
    # ==========================================
    print(f"--- Loading System (mode: {args.mode}) ---")
    model, tokenizer = load_base_model(args)
    model, resolve_adapter = SETUP_FUNCS[args.mode](model, args)

    # ==========================================
    # 4. INFERENCE LOOP
    # ==========================================
    print(f"\n--- Starting Evaluation on {args.test_file} ---")

    results = []

    with open(args.test_file, 'r') as f:
        test_samples = [json.loads(line) for line in f]

    if args.max_samples:
        test_samples = test_samples[:args.max_samples]

    for sample in tqdm(test_samples, desc="Processing Images"):
        image_path = sample.get("image")
        ground_truth = sample.get("text", "")
        critique_type = sample.get("critique_type", "shared")

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Skipping bad image {image_path}: {e}")
            continue

        prompt_text = get_prompt_for_type(critique_type)

        # Select the adapter for this critique type. None means run the plain
        # base model (base mode, or a merged-in shared adapter).
        adapter_name = resolve_adapter(critique_type)
        if adapter_name is None:
            active = "base_only" if args.mode == "base" else "merged_base"
            disabled = model.disable_adapter() if isinstance(model, PeftModel) else contextlib.nullcontext()
            with disabled:
                prediction = generate(model, tokenizer, image, prompt_text, args)
        else:
            model.set_adapter(adapter_name)
            # Handle active adapter naming depending on PEFT version
            active = str(getattr(model, "active_adapter", None)
                         or getattr(model, "active_adapters", adapter_name))
            prediction = generate(model, tokenizer, image, prompt_text, args)

        results.append({
            "image": image_path,
            "type": critique_type,
            "active_adapters": active,
            "prompt": prompt_text,
            "ground_truth": ground_truth,
            "prediction": prediction
        })

    # ==========================================
    # 5. SAVE RESULTS
    # ==========================================
    output_file = args.output_file or f"evaluation_results_{args.mode}.jsonl"
    print(f"\nSaving results to {output_file}")
    with open(output_file, 'w') as f:
        for res in results:
            f.write(json.dumps(res) + "\n")

    # Calculate and display total time
    elapsed_time = time.time() - start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\nProcessed {len(results)} samples")
    print(f"Total time: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}")


if __name__ == "__main__":
    main()
