import os
import json
import re
import argparse
import asyncio
from pathlib import Path
from datetime import datetime
import pandas as pd
from anthropic import AsyncAnthropic
from tqdm.asyncio import tqdm as async_tqdm
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# System instruction for Claude
SYSTEM_INSTRUCTION = """
You are a Lead Photography Editor training specialized AI experts. 
Your goal is to synthesize noisy social media comments into distinct, highly specialized critiques.

Rules:
1. Synthesize: Combine related comments. Ignore low-effort/off-topic chatter.
2. Nulls: If a category is not mentioned, return null.
3. STRICT PERSONA SEPARATION: You must write each critique using a completely different vocabulary, tone, and sentence structure.
   - Shared Critique: Write like a police report. Dry, factual, purely descriptive. No adjectives.
   - Composition: Write like an eccentric art professor. Focus on geometry, flow, and visual weight. Use dynamic, structural language.
   - Lighting/Color: Write like a cinematic colorist. Focus on mood, photons, shadows, and color theory. Use emotive, light-based language.
   - Technical: Write like a sterile camera manual. Focus on optics, sensors, and physics. Use harsh, technical terminology.
"""

def build_prompt(comments):
    comment_text = "\n- ".join([str(c) for c in comments if len(str(c)) > 5])
    return f"""
Analyze the user comments and output a JSON object. Adhere strictly to the requested personas for each field.

User Comments:
- {comment_text}

Required JSON Structure:
{{
    "shared_critique": "[Factual, dry description of subject and setting]",
    "composition_critique": "[Artistic, geometric critique of framing and perspective]",
    "lighting_color_critique": "[Cinematic analysis of exposure and color grading]",
    "technical_critique": "[Sterile, optical breakdown of focus, noise, and artifacts]"
}}

Return ONLY the JSON object above. Do not include any other text or formatting.
"""


async def generate_content(client, prompt, model="claude-sonnet-4-20250514", max_retries=5):
    """Generate critique using Anthropic Claude API with retry logic (async)"""
    for attempt in range(max_retries):
        try:
            message = await client.messages.create(
                model=model,
                max_tokens=2048,
                system=SYSTEM_INSTRUCTION,
                messages=[{
                    "role": "user", 
                    "content": prompt
                }]
            )
            return {
                'text': message.content[0].text,
                'usage': {
                    'input_tokens': message.usage.input_tokens,
                    'output_tokens': message.usage.output_tokens
                }
            }
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = min(2 ** attempt, 30)  # Exponential backoff, max 30s
                await asyncio.sleep(wait_time)
            else:
                raise


def extract_json_from_text(text):
    """
    Aggressively extract JSON from text with various fallback strategies
    """
    # Strategy 1: Try direct parsing
    try:
        return json.loads(text.strip())
    except:
        pass
    
    # Strategy 2: Remove markdown code blocks
    cleaned = text.strip()
    if cleaned.startswith('```json'):
        cleaned = cleaned[7:]
    elif cleaned.startswith('```'):
        cleaned = cleaned[3:]
    
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3]
    
    try:
        return json.loads(cleaned.strip())
    except:
        pass
    
    # Strategy 3: Find JSON object using regex
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_pattern, text, re.DOTALL)
    
    for match in matches:
        try:
            parsed = json.loads(match)
            # Verify it has the expected keys
            expected_keys = {'shared_critique', 'composition_critique', 
                           'lighting_color_critique', 'technical_critique'}
            if any(key in parsed for key in expected_keys):
                return parsed
        except:
            continue
    
    # Strategy 4: Try to find JSON between first { and last }
    try:
        start = text.index('{')
        end = text.rindex('}') + 1
        potential_json = text[start:end]
        return json.loads(potential_json)
    except:
        pass
    
    # Strategy 5: Remove common prefixes/suffixes
    prefixes = ['Here is the JSON:', 'Here\'s the JSON:', 'JSON:', 'Output:']
    for prefix in prefixes:
        if prefix in text:
            text = text.split(prefix, 1)[1]
            try:
                return json.loads(text.strip())
            except:
                pass
    
    # If all fails, raise
    raise json.JSONDecodeError(f"Could not extract valid JSON from text", text, 0)


def parse_json_response(response_text):
    """Parse JSON response with aggressive extraction"""
    return extract_json_from_text(response_text)


def parse_error_log(log_path):
    """Parse error log and extract failed image paths"""
    failed_images = {}
    
    if not Path(log_path).exists():
        print(f"Error log not found: {log_path}")
        return failed_images
    
    with open(log_path, 'r') as f:
        for line in f:
            try:
                # Format: timestamp | ERROR_TYPE Error | image_path | error_msg
                parts = line.strip().split(' | ')
                if len(parts) >= 3:
                    error_type = parts[1].split()[0].lower()
                    image_path = parts[2]
                    error_msg = parts[3] if len(parts) > 3 else "Unknown error"
                    
                    if image_path not in failed_images:
                        failed_images[image_path] = {
                            'error_type': error_type,
                            'error_msg': error_msg,
                            'count': 1
                        }
                    else:
                        failed_images[image_path]['count'] += 1
            except:
                continue
    
    return failed_images


async def process_single_post(client, image_path, raw_comments, model, semaphore, max_retries=5):
    """Process a single post asynchronously with configurable retries"""
    async with semaphore:
        last_error = None
        
        # Retry loop for JSON parsing failures
        for attempt in range(max_retries):
            try:
                # Generate content
                prompt = build_prompt(raw_comments)
                response = await generate_content(client, prompt, model=model, max_retries=3)
                
                # Parse JSON with aggressive extraction
                critique_data = parse_json_response(response['text'])
                
                # Create record
                record = {
                    "image_path": image_path,
                    "original_comments_count": len(raw_comments),
                    "processed_timestamp": datetime.now().isoformat(),
                    "reprocessed": True,
                    "parse_attempts": attempt + 1,
                    "input_tokens": response['usage']['input_tokens'],
                    "output_tokens": response['usage']['output_tokens'],
                    **critique_data
                }
                
                return {
                    'success': True, 
                    'record': record, 
                    'error': None,
                    'usage': response['usage']
                }
                
            except json.JSONDecodeError as e:
                last_error = ('json', str(e), image_path)
                if attempt < max_retries - 1:
                    await asyncio.sleep(0.5)  # Brief pause before retry
                continue
                
            except Exception as e:
                last_error = ('api', str(e), image_path)
                break  # Don't retry API errors
        
        # All retries exhausted
        return {
            'success': False, 
            'record': None, 
            'error': last_error,
            'usage': None
        }


async def reprocess_failed(
    original_dataset_path,
    error_log_path,
    output_dir,
    successful_results_path=None,
    api_key=None,
    model="claude-sonnet-4-20250514",
    max_concurrent=10,
    max_retries=5,
    error_types=None
):
    """
    Reprocess failed images from error log
    
    Args:
        original_dataset_path: Path to original pickle file with comments
        error_log_path: Path to error log from distillation
        output_dir: Directory to save reprocessed results
        successful_results_path: Optional path to merge with successful results
        api_key: Anthropic API key
        model: Claude model to use
        max_concurrent: Max concurrent requests
        max_retries: Max retries per image for JSON parsing failures
        error_types: List of error types to reprocess (e.g., ['json', 'api']). None = all
    """
    # Setup
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    new_error_log_path = output_dir / "reprocess_errors.log"
    
    # Initialize client
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not found")
    
    client = AsyncAnthropic(api_key=api_key)
    
    # Parse error log
    print(f"Parsing error log: {error_log_path}")
    failed_images = parse_error_log(error_log_path)
    
    if not failed_images:
        print("No failed images found in error log!")
        return None
    
    # Filter by error type if specified
    if error_types:
        failed_images = {
            k: v for k, v in failed_images.items() 
            if v['error_type'] in error_types
        }
    
    print(f"Found {len(failed_images)} failed images to reprocess")
    
    # Load original dataset
    print(f"Loading original dataset: {original_dataset_path}")
    posts = pd.read_pickle(original_dataset_path)
    posts_dict = {row['im_paths']: row for _, row in posts.iterrows()}
    
    # Find posts to reprocess
    posts_to_process = []
    not_found = []
    
    for image_path, error_info in failed_images.items():
        if image_path in posts_dict:
            row = posts_dict[image_path]
            raw_comments = row['first_level_comments_values']
            
            if isinstance(raw_comments, list) and len(raw_comments) > 0:
                posts_to_process.append((image_path, raw_comments))
            else:
                print(f"  Skipping {image_path}: no valid comments")
        else:
            not_found.append(image_path)
    
    if not_found:
        print(f"\nWarning: {len(not_found)} images not found in original dataset")
    
    print(f"\nReprocessing {len(posts_to_process)} images with up to {max_retries} retries per image...")
    
    # Statistics
    stats = {
        'total_failed': len(failed_images),
        'attempted': len(posts_to_process),
        'success': 0,
        'json_errors': 0,
        'api_errors': 0,
        'not_found': len(not_found),
        'total_input_tokens': 0,
        'total_output_tokens': 0,
        'total_tokens': 0
    }
    
    # Semaphore to limit concurrent requests
    semaphore = asyncio.Semaphore(max_concurrent)
    
    # Open error log
    error_log = open(new_error_log_path, 'w')
    
    buffer = []
    
    try:
        # Create tasks
        tasks = [
            process_single_post(client, image_path, raw_comments, model, semaphore, max_retries)
            for image_path, raw_comments in posts_to_process
        ]
        
        # Process with progress bar
        print(f"Processing with {max_concurrent} concurrent requests...")
        results = await async_tqdm.gather(*tasks, desc="Reprocessing")
        
        # Process results
        for (image_path, _), result in zip(posts_to_process, results):
            if result['success']:
                buffer.append(result['record'])
                stats['success'] += 1
                
                # Track token usage
                if result['usage']:
                    stats['total_input_tokens'] += result['usage']['input_tokens']
                    stats['total_output_tokens'] += result['usage']['output_tokens']
                    stats['total_tokens'] += result['usage']['input_tokens'] + result['usage']['output_tokens']
            else:
                error_type, error_msg, error_path = result['error']
                if error_type == 'json':
                    stats['json_errors'] += 1
                else:
                    stats['api_errors'] += 1
                
                error_log_msg = f"{datetime.now().isoformat()} | {error_type.upper()} Error | {error_path} | {error_msg}\n"
                error_log.write(error_log_msg)
    
    finally:
        error_log.close()
    
    # Save reprocessed results
    if buffer:
        print("\nSaving reprocessed results...")
        
        reprocessed_df = pd.DataFrame(buffer)
        
        # Save reprocessed data
        reprocessed_pickle = output_dir / "reprocessed_critiques.pkl"
        reprocessed_json = output_dir / "reprocessed_critiques.json"
        reprocessed_csv = output_dir / "reprocessed_critiques.csv"
        
        reprocessed_df.to_pickle(reprocessed_pickle)
        print(f"Saved reprocessed pickle: {reprocessed_pickle}")
        
        reprocessed_df.to_json(reprocessed_json, orient='records', indent=2)
        print(f"Saved reprocessed JSON: {reprocessed_json}")
        
        reprocessed_df.to_csv(reprocessed_csv, index=False)
        print(f"Saved reprocessed CSV: {reprocessed_csv}")
        
        # Merge with successful results if provided
        if successful_results_path and Path(successful_results_path).exists():
            print(f"\nMerging with successful results from: {successful_results_path}")
            successful_df = pd.read_pickle(successful_results_path)
            
            # Remove reprocessed images from successful set
            reprocessed_paths = set(reprocessed_df['image_path'])
            successful_df = successful_df[~successful_df['image_path'].isin(reprocessed_paths)]
            
            # Combine
            combined_df = pd.concat([successful_df, reprocessed_df], ignore_index=True)
            
            # Save combined
            combined_pickle = output_dir / "distilled_critiques_claude_complete.pkl"
            combined_json = output_dir / "distilled_critiques_claude_complete.json"
            combined_csv = output_dir / "distilled_critiques_claude_complete.csv"
            
            combined_df.to_pickle(combined_pickle)
            print(f"Saved combined pickle: {combined_pickle}")
            
            combined_df.to_json(combined_json, orient='records', indent=2)
            print(f"Saved combined JSON: {combined_json}")
            
            combined_df.to_csv(combined_csv, index=False)
            print(f"Saved combined CSV: {combined_csv}")
            
            print(f"\nCombined dataset: {len(combined_df)} total records")
    
    # Calculate costs (as of Jan 2026)
    input_cost = (stats['total_input_tokens'] / 1_000_000) * 3.0
    output_cost = (stats['total_output_tokens'] / 1_000_000) * 15.0
    total_cost = input_cost + output_cost
    
    # Print statistics
    print("\n" + "="*60)
    print("REPROCESSING COMPLETE")
    print("="*60)
    print(f"Total failed images:    {stats['total_failed']}")
    print(f"Attempted to reprocess: {stats['attempted']}")
    print(f"Successfully recovered: {stats['success']}")
    print(f"Still failing (JSON):   {stats['json_errors']}")
    print(f"Still failing (API):    {stats['api_errors']}")
    print(f"Not found in dataset:   {stats['not_found']}")
    print(f"Recovery rate:          {stats['success']/max(stats['attempted'],1)*100:.1f}%")
    print("="*60)
    print("TOKEN USAGE")
    print("="*60)
    print(f"Input tokens:           {stats['total_input_tokens']:,}")
    print(f"Output tokens:          {stats['total_output_tokens']:,}")
    print(f"Total tokens:           {stats['total_tokens']:,}")
    if stats['success'] > 0:
        print(f"Avg tokens per image:   {stats['total_tokens']/stats['success']:.0f}")
    print("="*60)
    print("ESTIMATED COST (Claude Sonnet 4)")
    print("="*60)
    print(f"Input cost:             ${input_cost:.4f}")
    print(f"Output cost:            ${output_cost:.4f}")
    print(f"Total cost:             ${total_cost:.4f}")
    if stats['success'] > 0:
        print(f"Cost per image:         ${total_cost/stats['success']:.4f}")
    print("="*60)
    
    if stats['json_errors'] > 0 or stats['api_errors'] > 0:
        print(f"\nCheck new error log: {new_error_log_path}")
    
    # Save token usage stats
    stats_path = output_dir / "token_usage_stats.json"
    with open(stats_path, 'w') as f:
        json.dump({
            **stats,
            'estimated_cost_usd': total_cost,
            'model': model,
            'max_retries': max_retries,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2)
    print(f"\nToken stats saved to: {stats_path}")
    
    return buffer


def main():
    parser = argparse.ArgumentParser(
        description="Reprocess failed images from distillation error log"
    )
    parser.add_argument(
        "--original-dataset",
        type=str,
        required=True,
        help="Path to original pickle file with comments"
    )
    parser.add_argument(
        "--error-log",
        type=str,
        required=True,
        help="Path to error log from distillation"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for reprocessed results"
    )
    parser.add_argument(
        "--successful-results",
        type=str,
        help="Path to successful results pickle to merge with (optional)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-20250514",
        help="Claude model to use"
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=100,
        help="Maximum concurrent API requests"
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum retries per image for JSON parsing failures"
    )
    parser.add_argument(
        "--error-types",
        nargs='+',
        choices=['json', 'api'],
        help="Only reprocess specific error types (default: all)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        help="Anthropic API key (defaults to ANTHROPIC_API_KEY env variable)"
    )
    
    args = parser.parse_args()
    
    # Run reprocessing
    asyncio.run(reprocess_failed(
        original_dataset_path=args.original_dataset,
        error_log_path=args.error_log,
        output_dir=args.output,
        successful_results_path=args.successful_results,
        api_key=args.api_key,
        model=args.model,
        max_concurrent=args.max_concurrent,
        max_retries=args.max_retries,
        error_types=args.error_types
    ))


if __name__ == "__main__":
    main()