#!/usr/bin/env python3
"""
Prepare training data for prompt-based router.
Uses combinatorial generation to create diverse training data and prevent overfitting.
"""

import argparse
import json
import random
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# Both routers train on the same records, tagged so one file serves both:
# the text router reads the prompt, the multimodal router reads prompt + image.
# Tagging at write time (after the split) means both routers get identical
# train/val/test partitions, so their scores are directly comparable.
ROUTER_TARGETS = ["text_only", "multimodal"]

PCCD_FIELD_TO_EXPERT = {
    "general_impression": ("shared", 0),
    "subject_of_photo":   ("shared", 0),
    "composition":        ("composition", 1),
    "color_lighting":     ("lighting", 2),
    "focus":              ("technical", 3),
    "depth_of_field":     ("technical", 3),
    "use_of_camera":      ("technical", 3),
}


def write_split(output_file, records):
    """Writes one JSONL split, emitting each record once per router target."""
    written = 0
    with open(output_file, "w", encoding="utf-8") as f:
        for record in records:
            for target in ROUTER_TARGETS:
                f.write(json.dumps({**record, "router_target": target}) + "\n")
                written += 1
    return written


def create_pccd_router_dataset(
    input_file, output_dir, image_root=None, min_length=10,
    train_ratio=0.8, val_ratio=0.1, test_ratio=0.1,
    random_seed=42, dedupe=False
):
    import re

    def clean_text(s):
        return re.sub(r'\s+', ' ', s).strip() if isinstance(s, str) else ""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading PCCD data from {input_file}")
    with open(input_file, encoding="utf-8") as f:
        data = json.load(f)

    records, seen = [], set()

    for row in tqdm(data, desc="Processing PCCD records"):
        title = clean_text(row.get("title", ""))
        image_path = str(Path(image_root) / title) if image_root and title else title

        for field, (expert, label) in PCCD_FIELD_TO_EXPERT.items():
            prompt = clean_text(row.get(field, ""))
            if len(prompt) < min_length:
                continue
            if dedupe:
                key = (prompt, label)
                if key in seen:
                    continue
                seen.add(key)
            records.append({"prompt": prompt, "image": image_path, "label": label, "expert": expert})

    print(f"\nGenerated {len(records)} records")

    temp_records, test_records = train_test_split(
        records, test_size=test_ratio, random_state=random_seed,
        stratify=[r["label"] for r in records]
    )
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    train_records, val_records = train_test_split(
        temp_records, test_size=val_size_adjusted, random_state=random_seed,
        stratify=[r["label"] for r in temp_records]
    )

    for split_name, split_records in [("train", train_records), ("val", val_records), ("test", test_records)]:
        out = output_dir / f"prompt_router_{split_name}.jsonl"
        written = write_split(out, split_records)
        print(f"  {split_name}: {len(split_records)} samples -> {written} rows ({len(ROUTER_TARGETS)} router targets)")

    print("\nPCCD router dataset generation complete.")


def generate_dynamic_prompt(critique_type):
    """
    Generates highly diverse prompts using combinatorics to prevent classifier memorization.
    """
    if critique_type == 'shared':
        actions = ["Describe", "Tell me about", "What is happening in", "Give me a general overview of", "Break down the contents of", "Summarize"]
        subjects = ["this image", "this photo", "the picture", "this shot", "what you see here", "the subject matter"]
        modifiers = [" in detail", " objectively", " without aesthetic judgment", " please", "", "?"]
        
    elif critique_type == 'composition':
        actions = ["Analyze", "Critique", "Evaluate", "Review", "What are your thoughts on", "How is"]
        subjects = ["the composition", "the framing", "the rule of thirds", "the visual balance", "the leading lines", "the perspective", "the geometry"]
        modifiers = [" in this image", " here", " in this shot", " holding up?", " used?", ""]
        
    elif critique_type == 'lighting':
        actions = ["Analyze", "Break down", "Evaluate", "What is the status of", "Critique", "Check"]
        subjects = ["the lighting", "the exposure", "the color grading", "the white balance", "the shadows and highlights", "the saturation"]
        modifiers = [" in this photo", " here", " looking like?", " accurate?", ""]
        
    elif critique_type == 'technical':
        actions = ["Analyze", "Review", "Check", "How is", "Critique", "Look closely at"]
        subjects = ["the technical quality", "the sharpness", "the focus", "the noise and grain", "the lens distortion", "the ISO artifacts"]
        modifiers = [" of this image", " here", "?", " affecting the shot?", ""]
    
    else:
        return "Analyze this image."

    # Randomly assemble a sentence structure
    structure = random.choice([
        f"{random.choice(actions)} {random.choice(subjects)}{random.choice(modifiers)}",
        f"Can you {random.choice(actions).lower()} {random.choice(subjects)}{random.choice(modifiers)}",
        f"I need you to {random.choice(actions).lower()} {random.choice(subjects)}",
        f"{random.choice(subjects).capitalize()} - {random.choice(actions).lower()} it."
    ])
    
    # Clean up any weird punctuation combinations (e.g., "??", " .")
    structure = structure.replace("??", "?").replace(" .", ".").strip()
    return structure


def create_prompt_router_dataset(
    input_file, output_dir, strip_prefix=None, min_length=10,
    train_ratio=0.8, val_ratio=0.1, test_ratio=0.1,
    random_seed=42, samples_per_critique=3
):
    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from {input_file}")
    input_path = Path(input_file)
    
    if input_path.suffix == '.pkl': df = pd.read_pickle(input_file)
    elif input_path.suffix == '.json': df = pd.read_json(input_file)
    elif input_path.suffix == '.csv': df = pd.read_csv(input_file)
    else: raise ValueError(f"Unsupported file format: {input_path.suffix}")
    
    # UPDATED: Included the Shared expert
    critique_map = {
        'shared': ('shared_critique', 0),
        'composition': ('composition_critique', 1),
        'lighting': ('lighting_color_critique', 2),
        'technical': ('technical_critique', 3)
    }
    
    records = []
    stats = { 'total_processed': 0 }
    for k in critique_map.keys(): stats[f'{k}_samples'] = 0
    
    random.seed(random_seed)
    
    print("Processing records and generating combinatorial prompts...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Creating prompt samples"):
        image_path = row.get('image_path', '')
        
        if strip_prefix and image_path.startswith(strip_prefix):
            image_path = image_path[len(strip_prefix):].lstrip('/')
            
        stats['total_processed'] += 1
        
        for expert_name, (col_name, label) in critique_map.items():
            critique_text = row.get(col_name)
            
            if critique_text and isinstance(critique_text, str) and len(critique_text.strip()) >= min_length:
                
                # Generate N unique combinatorial prompts for this instance
                for _ in range(samples_per_critique):
                    prompt = generate_dynamic_prompt(expert_name)
                    records.append({
                        'prompt': prompt,
                        'image': image_path,
                        'label': label,
                        'expert': expert_name
                    })
                    stats[f'{expert_name}_samples'] += 1
    
    print(f"\nGenerated {len(records)} unique prompt-label pairs")
    
    print("\nSplitting into train/val/test...")
    temp_records, test_records = train_test_split(
        records, test_size=test_ratio, random_state=random_seed, stratify=[r['label'] for r in records]
    )
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    train_records, val_records = train_test_split(
        temp_records, test_size=val_size_adjusted, random_state=random_seed, stratify=[r['label'] for r in temp_records]
    )
    
    # Write to files
    for split_name, split_records in [('train', train_records), ('val', val_records), ('test', test_records)]:
        output_file = output_dir / f'prompt_router_{split_name}.jsonl'
        written = write_split(output_file, split_records)
        print(f"  {split_name}: {len(split_records)} samples -> {written} rows ({len(ROUTER_TARGETS)} router targets)")

    print("\nDataset generation complete.")

def main():
    parser = argparse.ArgumentParser(description="Prepare prompt-based router training data")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--mode", type=str, default="rpcd", choices=["rpcd", "pccd"],
                        help="'rpcd': synthetic prompts from distilled data; 'pccd': raw attribute text as prompt")
    parser.add_argument("--strip-prefix", type=str, default=None)
    parser.add_argument("--samples-per-critique", type=int, default=3)
    parser.add_argument("--image-root", type=str, default=None,
                        help="(pccd only) root dir for PCCD images")
    parser.add_argument("--dedupe", action="store_true",
                        help="(pccd only) deduplicate identical (prompt, label) pairs")
    args = parser.parse_args()

    if args.mode == "pccd":
        create_pccd_router_dataset(
            input_file=args.input, output_dir=args.output,
            image_root=args.image_root, dedupe=args.dedupe,
        )
    else:
        create_prompt_router_dataset(
            input_file=args.input, output_dir=args.output,
            strip_prefix=args.strip_prefix, samples_per_critique=args.samples_per_critique
        )

if __name__ == "__main__":
    main()