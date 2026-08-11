import argparse
import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split


def create_training_record(image_path, critique_text, critique_type):
    """
    Create a training record in the format expected by most fine-tuning APIs.
    Adjust format based on your training framework (OpenAI, Anthropic, etc.)
    """
    return {
        "image": image_path,
        "text": critique_text,
        "critique_type": critique_type
    }


def split_dataset(
    input_file,
    output_dir,
    image_base_path=None,
    min_length=10,
    format_type="basic",
    strip_prefix=None,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    random_seed=42,
    separate_by_availability=True,
    include_combined=False,  # NEW: Option to create combined expert
    combined_separator="\n\n"  # NEW: Separator between critique sections
):
    """
    Split distilled critiques into separate training files with train/val/test splits.
    
    Args:
        input_file: Path to input pickle/json file
        output_dir: Directory to save training files
        image_base_path: Optional base path to prepend to image paths
        min_length: Minimum character length for valid critiques
        format_type: Output format ('basic', 'openai', 'anthropic')
        strip_prefix: Optional prefix to strip from image paths (e.g., '/data/RPCD')
        train_ratio: Proportion of data for training (default: 0.8)
        val_ratio: Proportion of data for validation (default: 0.1)
        test_ratio: Proportion of data for testing (default: 0.1)
        random_seed: Random seed for reproducibility (default: 42)
        separate_by_availability: Only use images where target critique exists (default: True)
        include_combined: Create a combined expert with all critiques (default: False)
        combined_separator: Separator between critique sections (default: "\n\n")
    """
    # Validate ratios
    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    
    # Setup
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"Loading data from {input_file}")
    input_path = Path(input_file)
    
    if input_path.suffix == '.pkl':
        df = pd.read_pickle(input_file)
    elif input_path.suffix == '.json':
        df = pd.read_json(input_file)
    elif input_path.suffix == '.csv':
        df = pd.read_csv(input_file)
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")
    
    print(f"Total records: {len(df)}")
    
    # Prepare output files for each split
    critique_types = ['shared', 'composition', 'lighting', 'technical']
    if include_combined:
        critique_types.append('combined')
    splits = ['train', 'val', 'test']
    
    files = {}
    for critique_type in critique_types:
        files[critique_type] = {
            'train': output_dir / f"train_{critique_type}.jsonl",
            'val': output_dir / f"val_{critique_type}.jsonl",
            'test': output_dir / f"test_{critique_type}.jsonl"
        }
    
    # Map critique type to column name
    critique_column_map = {
        'shared': 'shared_critique',
        'composition': 'composition_critique',
        'lighting': 'lighting_color_critique',
        'technical': 'technical_critique'
    }
    
    # Order for combined critiques
    combined_order = ['shared', 'composition', 'lighting', 'technical']
    
    # Collect valid records for each critique type
    records = {ctype: [] for ctype in critique_types}
    
    # Statistics
    stats = {
        'total_records': len(df),
        'shared_valid': 0,
        'shared_null': 0,
        'composition_valid': 0,
        'composition_null': 0,
        'lighting_valid': 0,
        'lighting_null': 0,
        'technical_valid': 0,
        'technical_null': 0,
    }
    
    if include_combined:
        stats['combined_valid'] = 0
        stats['combined_null'] = 0
    
    # Track availability patterns
    availability_stats = {
        'shared_only': 0,
        'composition_only': 0,
        'lighting_only': 0,
        'technical_only': 0,
        'multiple_available': 0
    }
    
    if include_combined:
        availability_stats['all_four_available'] = 0
        availability_stats['three_available'] = 0
        availability_stats['two_available'] = 0
    
    # Process each record and collect valid critiques
    print("Processing records...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing dataset"):
        image_path = row['image_path']
        
        # Strip prefix if provided
        if strip_prefix and image_path.startswith(strip_prefix):
            image_path = image_path[len(strip_prefix):]
            # Remove leading slash if present after stripping
            image_path = image_path.lstrip('/')
        
        # Prepend base path if provided
        if image_base_path:
            image_path = str(Path(image_base_path) / image_path)
        
        # Check which critiques are available
        available_critiques = []
        critique_texts = {}
        for ctype, col_name in critique_column_map.items():
            critique_text = row.get(col_name)
            if critique_text and isinstance(critique_text, str) and len(critique_text.strip()) >= min_length:
                available_critiques.append(ctype)
                critique_texts[ctype] = critique_text.strip()
        
        # Track availability pattern
        if len(available_critiques) == 1:
            availability_stats[f'{available_critiques[0]}_only'] += 1
        elif len(available_critiques) > 1:
            availability_stats['multiple_available'] += 1
        
        if include_combined:
            if len(available_critiques) == 4:
                availability_stats['all_four_available'] += 1
            elif len(available_critiques) == 3:
                availability_stats['three_available'] += 1
            elif len(available_critiques) == 2:
                availability_stats['two_available'] += 1
        
        # Process individual critique types
        for critique_type, col_name in critique_column_map.items():
            critique_text = row.get(col_name)
            
            if critique_text and isinstance(critique_text, str) and len(critique_text.strip()) >= min_length:
                # This critique is valid
                if separate_by_availability:
                    record = format_record(
                        image_path, 
                        critique_text.strip(), 
                        critique_type, 
                        format_type,
                        row
                    )
                    # Add metadata about available critiques
                    if format_type == 'custom':
                        record['available_critiques'] = available_critiques
                    
                    records[critique_type].append(record)
                    stats[f'{critique_type}_valid'] += 1
                else:
                    record = format_record(
                        image_path, 
                        critique_text.strip(), 
                        critique_type, 
                        format_type,
                        row
                    )
                    records[critique_type].append(record)
                    stats[f'{critique_type}_valid'] += 1
            else:
                stats[f'{critique_type}_null'] += 1
        
        # NEW: Process combined expert
        if include_combined and len(available_critiques) > 0:
            # Combine critiques in order: shared, composition, lighting, technical
            combined_parts = []
            
            for ctype in combined_order:
                if ctype in critique_texts:
                    # Add section header
                    combined_parts.append(critique_texts[ctype])
            
            if combined_parts:
                combined_text = combined_separator.join(combined_parts)
                
                record = format_record(
                    image_path,
                    combined_text,
                    'combined',
                    format_type,
                    row
                )
                
                if format_type == 'custom':
                    record['available_critiques'] = available_critiques
                    record['num_critiques'] = len(available_critiques)
                
                records['combined'].append(record)
                stats['combined_valid'] += 1
            else:
                stats['combined_null'] += 1
    
    # Split and write each critique type
    print("\nSplitting into train/val/test sets...")
    for critique_type in critique_types:
        critique_records = records[critique_type]
        
        if len(critique_records) == 0:
            print(f"Warning: No valid records for {critique_type}")
            stats[f'{critique_type}_train'] = 0
            stats[f'{critique_type}_val'] = 0
            stats[f'{critique_type}_test'] = 0
            continue
        
        # Calculate split sizes
        n_total = len(critique_records)
        
        if n_total < 3:
            print(f"Warning: Too few records for {critique_type} ({n_total}), writing all to train")
            train_records = critique_records
            val_records = []
            test_records = []
        else:
            # First split: train+val vs test
            temp_records, test_records = train_test_split(
                critique_records,
                test_size=test_ratio,
                random_state=random_seed
            )
            
            # Second split: train vs val
            val_size_adjusted = val_ratio / (train_ratio + val_ratio)
            train_records, val_records = train_test_split(
                temp_records,
                test_size=val_size_adjusted,
                random_state=random_seed
            )
        
        # Write splits to files
        for split_name, split_records in [
            ('train', train_records),
            ('val', val_records),
            ('test', test_records)
        ]:
            output_file = files[critique_type][split_name]
            with open(output_file, 'w', encoding='utf-8') as f:
                for record in split_records:
                    f.write(json.dumps(record) + '\n')
            
            stats[f'{critique_type}_{split_name}'] = len(split_records)
        
        print(f"  {critique_type}: {len(train_records)} train, {len(val_records)} val, {len(test_records)} test")
    
    # Print statistics
    print("\n" + "="*70)
    print("DATASET SPLIT COMPLETE")
    print("="*70)
    print(f"Total records processed: {stats['total_records']}")
    print(f"Random seed: {random_seed}")
    print(f"Split ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    print("="*70)
    print("Critique Availability Patterns:")
    print(f"  Shared only:           {availability_stats['shared_only']:>8}")
    print(f"  Composition only:      {availability_stats['composition_only']:>8}")
    print(f"  Lighting only:         {availability_stats['lighting_only']:>8}")
    print(f"  Technical only:        {availability_stats['technical_only']:>8}")
    print(f"  Multiple available:    {availability_stats['multiple_available']:>8}")
    
    if include_combined:
        print(f"  All four available:    {availability_stats['all_four_available']:>8}")
        print(f"  Three available:       {availability_stats['three_available']:>8}")
        print(f"  Two available:         {availability_stats['two_available']:>8}")
    
    print("="*70)
    print("Valid critiques by type:")
    for critique_type in critique_types:
        valid = stats.get(f'{critique_type}_valid', 0)
        null = stats.get(f'{critique_type}_null', 0)
        train_count = stats.get(f'{critique_type}_train', 0)
        val_count = stats.get(f'{critique_type}_val', 0)
        test_count = stats.get(f'{critique_type}_test', 0)
        total_split = train_count + val_count + test_count
        print(f"  {critique_type.capitalize():<12} Valid: {valid:>6}, Null: {null:>6}")
        print(f"                 → Train: {train_count:>6}, Val: {val_count:>5}, Test: {test_count:>5}")
    print("="*70)
    print("\nOutput files:")
    for critique_type in critique_types:
        for split_name in splits:
            path = files[critique_type][split_name]
            if path.exists():
                file_size = path.stat().st_size / (1024 * 1024)  # MB
                count = stats.get(f'{critique_type}_{split_name}', 0)
                print(f"  {path.name:<30} {count:>6} records, {file_size:>8.2f} MB")
    print("="*70)
    
    # Add availability stats to final stats
    stats.update(availability_stats)
    
    # If combined was created, save a sample
    if include_combined and len(records['combined']) > 0:
        sample_file = output_dir / "combined_example.json"
        with open(sample_file, 'w') as f:
            json.dump(records['combined'][0], f, indent=2)
        print(f"Combined critique example saved to: {sample_file}")
    
    return stats


def format_record(image_path, critique_text, critique_type, format_type, original_row=None):
    """
    Format a training record based on the specified format type.
    
    Args:
        image_path: Path to the image
        critique_text: The critique text
        critique_type: Type of critique (shared, composition, lighting, technical, combined)
        format_type: Output format ('basic', 'openai', 'anthropic', 'custom')
        original_row: Original DataFrame row for additional context
    """
    if format_type == 'basic':
        return {
            "image": image_path,
            "text": critique_text,
            "critique_type": critique_type
        }
    
    elif format_type == 'openai':
        # OpenAI fine-tuning format (for vision models)
        prompt_text = f"Provide a {critique_type} critique of this photograph." if critique_type != 'combined' else "Provide a comprehensive critique of this photograph covering all aspects."
        
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_path}},
                        {"type": "text", "text": prompt_text}
                    ]
                },
                {
                    "role": "assistant",
                    "content": critique_text
                }
            ]
        }
    
    elif format_type == 'anthropic':
        # Anthropic Claude format
        prompt_text = f"Analyze this photograph and provide a {critique_type} critique." if critique_type != 'combined' else "Analyze this photograph and provide a comprehensive critique covering all aspects."
        
        return {
            "system": "You are a professional photography critic.",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "path", "path": image_path}},
                        {"type": "text", "text": prompt_text}
                    ]
                },
                {
                    "role": "assistant",
                    "content": critique_text
                }
            ]
        }
    
    elif format_type == 'custom':
        # Custom format with all metadata
        record = {
            "image_path": image_path,
            "critique_text": critique_text,
            "critique_type": critique_type
        }
        
        # Add metadata if available
        if original_row is not None:
            if 'original_comments_count' in original_row:
                record['original_comments_count'] = int(original_row['original_comments_count'])
            if 'processed_timestamp' in original_row:
                record['processed_timestamp'] = str(original_row['processed_timestamp'])
            if 'input_tokens' in original_row:
                record['input_tokens'] = int(original_row['input_tokens'])
            if 'output_tokens' in original_row:
                record['output_tokens'] = int(original_row['output_tokens'])
        
        return record
    
    else:
        raise ValueError(f"Unknown format_type: {format_type}")


def main():
    parser = argparse.ArgumentParser(
        description="Split distilled critiques into separate training files with train/val/test splits"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input file (pickle, json, or csv)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for training files"
    )
    parser.add_argument(
        "--image-base-path",
        type=str,
        help="Base path to prepend to image paths (e.g., /data/RPCD/photocritique/images/)"
    )
    parser.add_argument(
        "--strip-prefix",
        type=str,
        default=None,
        help="Prefix to strip from image paths, e.g. the machine-specific root the distillation ran on"
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=10,
        help="Minimum character length for valid critiques (default: 10)"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=['basic', 'openai', 'anthropic', 'custom'],
        default='basic',
        help="Output format type (default: basic)"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Proportion of data for training (default: 0.8)"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Proportion of data for validation (default: 0.1)"
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Proportion of data for testing (default: 0.1)"
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--no-separate-by-availability",
        action="store_true",
        help="Include all samples with valid critique regardless of other critiques"
    )
    parser.add_argument(
        "--include-combined",
        action="store_true",
        help="Create a combined expert with all available critiques concatenated"
    )
    parser.add_argument(
        "--combined-separator",
        type=str,
        default="\n\n",
        help="Separator between critique sections in combined expert (default: \\n\\n)"
    )
    
    args = parser.parse_args()
    
    # Run splitting
    split_dataset(
        input_file=args.input,
        output_dir=args.output,
        image_base_path=args.image_base_path,
        min_length=args.min_length,
        format_type=args.format,
        strip_prefix=args.strip_prefix,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
        separate_by_availability=not args.no_separate_by_availability,
        include_combined=args.include_combined,
        combined_separator=args.combined_separator
    )


if __name__ == "__main__":
    main()