"""Perplexity benchmark for Q-Bench and PhotoBench.

Two independent choices:

  --benchmark {qbench,photobench}   which dataset, and how its candidates are scored
  --mode      {base,experts}        raw Qwen3-VL, or router -> expert adapter

In `experts` mode the router runs first: it sees the prompt and the image the
user supplied, picks one of the four experts, and that expert's weighted adapter
answers. In `base` mode there is no router and no adapter - every item is scored
by the untuned model under the shared prompt.
"""

import argparse
import json
import os
import torch
from tqdm import tqdm
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

from semolora.router.inference import load_routers

from semolora.prompts import (
    COMPOSITION_EXPERT_PROMPT,
    LIGHTING_EXPERT_PROMPT,
    TECHNICAL_EXPERT_PROMPT,
    SHARED_EXPERT_PROMPT,
)

LETTERS = ["A", "B", "C", "D"]
EXPERTS = ["composition", "lighting", "technical"]

# Per-benchmark differences: which file, where progress is logged, and how the
# candidate list and ground truth are resolved.
BENCHMARKS = {
    "qbench": {
        "default_file": "benchmarks/QBench_v1_routed_cleaned.json",
        "default_log": {"experts": "benchmark_progress_qbench.jsonl",
                        "base": "benchmark_progress_qbench_base.jsonl"},
        "filter_na": True,    # drop 'N/A' options and remap the ground-truth index
        "log_letters": False,  # log the candidate text rather than its letter
    },
    "photobench": {
        "default_file": "benchmarks/PhotoBench_v1_routed.json",
        "default_log": {"experts": "benchmark_progress_log.jsonl",
                        "base": "benchmark_progress_log_base.jsonl"},
        "filter_na": False,
        "log_letters": True,
    },
}


def get_expert_prompt(critique_type):
    if critique_type == "composition": return COMPOSITION_EXPERT_PROMPT
    if critique_type == "lighting":    return LIGHTING_EXPERT_PROMPT
    if critique_type == "technical":   return TECHNICAL_EXPERT_PROMPT
    return SHARED_EXPERT_PROMPT


def resolve_candidates(item, spec, image_path):
    """Returns (candidates, ground_truth_idx) or None if the item is unusable."""
    all_candidates = item.get("candidates", [])
    correct_ans = item.get("correct_ans")

    if spec["filter_na"]:
        # --- FILTER OUT 'N/A' CANDIDATES AND RESOLVE GROUND TRUTH ---
        candidates = []
        ground_truth_idx = -1
        for i, cand in enumerate(all_candidates):
            if cand != "N/A":
                # If this candidate is the historically correct option, record its new index
                if LETTERS[i] == correct_ans:
                    ground_truth_idx = len(candidates)
                candidates.append(cand)

        if ground_truth_idx == -1:
            print(f"\nSkipping item due to invalid ground truth: '{correct_ans}' for image {image_path}")
            return None
        return candidates, ground_truth_idx

    if correct_ans not in LETTERS:
        print(f"\nSkipping item due to invalid ground truth: '{correct_ans}' for image {image_path}")
        return None
    return all_candidates, LETTERS.index(correct_ans)


def calculate_perplexity(model, tokenizer, image, prompt_text, target_critique):
    """Calculates perplexity of the target_critique using the -100 masking trick."""
    model.eval()

    # ---------------------------------------------------------
    # 1. PROCESS PROMPT (To find out how many tokens to mask)
    # ---------------------------------------------------------
    prompt_messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text}
        ]}
    ]
    # Step 1a: Get the formatted string (includes <|im_start|>assistant at the end)
    prompt_string = tokenizer.apply_chat_template(prompt_messages, add_generation_prompt=True)

    # Step 1b: Convert string + image into tensors
    prompt_inputs = tokenizer(
        image,
        prompt_string,
        add_special_tokens=False,
        return_tensors="pt"
    )
    prompt_length = prompt_inputs.input_ids.shape[1]

    # ---------------------------------------------------------
    # 2. PROCESS FULL TEXT (Prompt + Option)
    # ---------------------------------------------------------
    full_messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text}
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": target_critique}
        ]}
    ]
    # Step 2a: Get the full formatted string
    full_string = tokenizer.apply_chat_template(full_messages, add_generation_prompt=False)

    # Step 2b: Convert full string + image into tensors
    raw_inputs = tokenizer(
        image,
        full_string,
        add_special_tokens=False,
        return_tensors="pt"
    )

    # Step 2c: Move to GPU AND cast dtypes correctly to avoid Float vs BFloat16 error
    inputs = {}
    for k, v in raw_inputs.items():
        if isinstance(v, torch.Tensor):
            if torch.is_floating_point(v):
                inputs[k] = v.to(model.device, dtype=model.dtype)
            else:
                inputs[k] = v.to(model.device)
        else:
            inputs[k] = v

    # ---------------------------------------------------------
    # 3. APPLY -100 MASKING & CALCULATE LOSS
    # ---------------------------------------------------------
    labels = inputs["input_ids"].clone()

    # Mask all tokens that belong to the prompt so they don't count towards the loss
    labels[0, :prompt_length] = -100

    # Add labels to the inputs dictionary
    inputs["labels"] = labels

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = model(**inputs)
        loss = outputs.loss

    if torch.isnan(loss):
        return float('inf')

    return torch.exp(loss).item()


def load_experts(model, checkpoint_dir, shared_path):
    """Loads the shared adapter and builds one weighted combination per expert."""
    print("Loading and Mixing Adapters...")
    model = PeftModel.from_pretrained(model, shared_path, adapter_name="shared")

    weighted_adapter_names = {"shared": "shared"}
    for expert in EXPERTS:
        adapter_path = f"{checkpoint_dir}/{expert}/qwen3_vl_lora_{expert}"
        try:
            model.load_adapter(adapter_path, adapter_name=expert)
            combo_name = f"weighted_{expert}"

            model.add_weighted_adapter(
                adapters=["shared", expert],
                weights=[0.5, 1.5],
                adapter_name=combo_name,
                combination_type="cat"
            )
            weighted_adapter_names[expert] = combo_name
            print(f"Created weighted combination for {expert}")
        except Exception as e:
            print(f"Could not load {expert}: {e}")

    return model, weighted_adapter_names


def parse_args():
    parser = argparse.ArgumentParser(description="Perplexity benchmark for Q-Bench / PhotoBench")
    parser.add_argument("--benchmark", type=str, required=True, choices=sorted(BENCHMARKS.keys()))
    parser.add_argument("--mode", type=str, default="experts", choices=["base", "experts"],
                        help="base: raw model, no router | experts: router picks the expert adapter")
    parser.add_argument("--benchmark_file", type=str, default=None,
                        help="Override the benchmark JSON for this dataset")
    parser.add_argument("--output_log_file", type=str, default=None,
                        help="Override the progress log (defaults differ per benchmark and mode)")

    # Adapters (experts mode)
    parser.add_argument("--checkpoint_dir", type=str, default="outputv2_mvp")
    parser.add_argument("--shared_adapter_path", type=str, default="output/shared/qwen3_vl_lora_shared")

    # Routers (experts mode)
    parser.add_argument("--routers", type=str, nargs="+", default=["text", "multimodal"],
                        choices=["text", "multimodal"],
                        help="Which routers to run in front of the experts")
    parser.add_argument("--text_router_weights", type=str, default="text_router_best.pt")
    parser.add_argument("--multimodal_router_weights", type=str,
                        default="output/multimodal_router/best_clip_router_weights.pt")
    parser.add_argument("--include_precomputed", action="store_true",
                        help="Also score the expert assignments already stored in the benchmark JSON")

    return parser.parse_args()


def main():
    args = parse_args()
    spec = BENCHMARKS[args.benchmark]

    benchmark_file = args.benchmark_file or spec["default_file"]
    output_log_file = args.output_log_file or spec["default_log"][args.mode]

    # 1. Load Data
    with open(benchmark_file, "r") as f:
        benchmark_data = json.load(f)

    # ==========================================
    # 1b. LOAD THE ROUTERS (stage one, experts mode only)
    # ==========================================
    routers = {}
    if args.mode == "experts":
        routers = load_routers(
            text_weights=args.text_router_weights if "text" in args.routers else None,
            multimodal_weights=args.multimodal_router_weights if "multimodal" in args.routers else None,
        )

    # Each entry is one routing strategy we score end-to-end.
    if args.mode == "base":
        route_names = ["base_model"]
    else:
        route_names = list(routers.keys())
        if args.include_precomputed:
            route_names += ["precomputed_text_router", "precomputed_multimodal_router"]

    # ==========================================
    # FAIL-SAFE: RESUME FROM LAST CHECKPOINT
    # ==========================================
    processed_paths = set()
    metrics = {name: {"correct": 0, "total": 0} for name in route_names}

    if os.path.exists(output_log_file):
        print(f"Found existing progress in {output_log_file}. Loading...")
        with open(output_log_file, "r") as f:
            for line in f:
                if not line.strip(): continue
                data = json.loads(line)
                processed_paths.add(data["image_path"])

                # Rebuild metrics from the saved file (older logs may lack some routes)
                for name in route_names:
                    if f"{name}_correct" not in data:
                        continue
                    metrics[name]["total"] += 1
                    if data[f"{name}_correct"]:
                        metrics[name]["correct"] += 1
        print(f"Resuming from item {len(processed_paths)}...")

    # 2. Load Base Model
    print("Loading Base Model...")
    model, tokenizer = FastVisionModel.from_pretrained(
            "unsloth/Qwen3-VL-8B-Instruct",
            load_in_4bit=False,
            device_map="auto",
            dtype=torch.bfloat16,
        )
    FastVisionModel.for_inference(model)

    # 3. Load & Combine Adapters (experts mode only; base runs the raw model)
    weighted_adapter_names = {}
    if args.mode == "experts":
        model, weighted_adapter_names = load_experts(
            model, args.checkpoint_dir, args.shared_adapter_path
        )

    # 4. Evaluation Loop (Streaming to disk)
    # Open the log file in "append" mode ("a") so we don't overwrite previous runs
    desc = "Evaluating Base Model with Perplexity" if args.mode == "base" else "Evaluating with Perplexity"
    with open(output_log_file, "a") as log_f:
        for item in tqdm(benchmark_data, desc=desc):
            image_path = item.get("local_image_path", "")

            if image_path in processed_paths:
                continue

            question = item.get("question", "")

            resolved = resolve_candidates(item, spec, image_path)
            if resolved is None:
                continue
            candidates, ground_truth_idx = resolved

            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                print(f"\nSkipping bad image {image_path}: {e}")
                continue

            # Prepare the dictionary that we will save to our log file
            item_result = {
                "image_path": image_path,
                "ground_truth": LETTERS[ground_truth_idx] if spec["log_letters"] else candidates[ground_truth_idx],
                "question": question
            }

            # --- STAGE 1: ROUTE ---
            # The router sees exactly what the user provides: the prompt and the image.
            if args.mode == "base":
                # No router, no adapter: the shared prompt for every item.
                assignments = [("base_model", "shared")]
            else:
                assignments = [(name, router.predict(question, image))
                               for name, router in routers.items()]
                if args.include_precomputed:
                    assignments.append(("precomputed_text_router", item.get("text_router", "shared")))
                    assignments.append(("precomputed_multimodal_router", item.get("multimodal_router", "shared")))

            # --- STAGE 2: SCORE THE CANDIDATES WITH THE SELECTED EXPERT ---
            for route_name, assigned_expert in assignments:

                if args.mode == "experts":
                    item_result[f"{route_name}_expert"] = assigned_expert
                    model.set_adapter(weighted_adapter_names.get(assigned_expert, "shared"))

                prompt_text = f"{get_expert_prompt(assigned_expert)}\nQuestion: {question}"
                perplexities = []

                for cand in candidates:
                    ppl = calculate_perplexity(model, tokenizer, image, prompt_text, cand)
                    perplexities.append(ppl)

                predicted_idx = perplexities.index(min(perplexities))
                is_correct = (predicted_idx == ground_truth_idx)

                # Track Metrics
                metrics[route_name]["total"] += 1
                if is_correct:
                    metrics[route_name]["correct"] += 1

                # Log predictions
                item_result[f"{route_name}_pred"] = LETTERS[predicted_idx] if spec["log_letters"] else candidates[predicted_idx]
                item_result[f"{route_name}_correct"] = is_correct

            # --- FAIL-SAFE: Write immediately to disk ---
            log_f.write(json.dumps(item_result) + "\n")
            log_f.flush() # Force OS to write to disk instantly

    # 5. Results
    print("\n" + "="*40)
    print(f"{args.benchmark.upper()} PERPLEXITY RESULTS ({args.mode})")
    print("="*40)
    for r_type in route_names:
        acc = (metrics[r_type]["correct"] / metrics[r_type]["total"]) * 100 if metrics[r_type]["total"] else 0
        print(f"{r_type.replace('_', ' ').title()}: {acc:.2f}% ({metrics[r_type]['correct']}/{metrics[r_type]['total']})")


if __name__ == "__main__":
    main()
