import os
import csv
import json
import random
import time
import argparse
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. THE SYSTEM PROMPTS
# ==========================================
PROMPTS = {
    "base_vs_expert": """
You are an elite Photography Editor evaluating AI-generated image critiques. 
Your job is to compare two candidate critiques against a "Gold Standard" Ground Truth.

CRITICAL RULES:
1. THE VERBOSITY PENALTY: The Gold Standard represents the ideal concise, synthesized length. Actively penalize candidates that generate unnecessarily long, chatty walls of text or conversational filler (e.g., "Based on the image...").
2. CONTENT ACCURACY: The winning candidate must accurately capture the specific visual critiques present in the Gold Standard.
3. STRICT PERSONA: Penalize candidates that start talking about unrelated concepts.

You must output a strictly formatted JSON object with your step-by-step reasoning and your final decision ("A", "B", or "Tie").
""",

    "monolithic_vs_expert": """
You are an elite Photography Editor evaluating AI-generated image critiques. 
Your job is to compare two candidate critiques against a "Gold Standard" Ground Truth.

CRITICAL RULES:
1. CONCEPT BLEED PENALTY: We are testing for strict task adherence. Actively penalize candidates that bleed into unrelated topics (e.g., discussing composition when the Gold Standard only discusses lighting).
2. DETAIL FIDELITY: Reward the candidate that captures the nuanced technical details present in the Gold Standard without drifting off-topic.
3. CONCISENESS: Both should be concise. Do not reward verbosity.

You must output a strictly formatted JSON object with your step-by-step reasoning and your final decision ("A", "B", or "Tie").
""",

    "solo_vs_shared_expert": """
You are an elite Photography Editor evaluating AI-generated image critiques. 
Your job is to compare two candidate critiques against a "Gold Standard" Ground Truth.

CRITICAL RULES:
Both candidates will likely have a similar concise style. Your job is to identify which candidate provides a more complete, nuanced, and structurally sound critique.
1. NUANCE AND COMPLETENESS: Reward the candidate that successfully bridges general visual context with the specific technical critique requested, mirroring the depth of the Gold Standard.
2. FACTUAL ACCURACY: Penalize any candidate that hallucinates details not present in the Gold Standard.

You must output a strictly formatted JSON object with your step-by-step reasoning and your final decision ("A", "B", or "Tie").
"""
}

def get_judge_prompt(prompt_text, ground_truth, cand_a, cand_b):
    return f"""
User Prompt: "{prompt_text}"

Gold Standard (Ground Truth):
{ground_truth}

Candidate A:
{cand_a}

Candidate B:
{cand_b}

Evaluate which candidate better matches the Gold Standard in factual accuracy, style, and according to your specific rules. 
Output JSON strictly in this format:
{{
    "reasoning": "<brief step-by-step explanation referencing your rules>",
    "winner": "<A, B, or Tie>"
}}
"""

def merge_results(baseline_file, experimental_file):
    """Merges baseline and experimental results based on image path and type."""
    baseline_data = {}
    with open(baseline_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            key = f"{item['image']}_{item['type']}"
            baseline_data[key] = item['prediction']
            
    merged = []
    with open(experimental_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            key = f"{item['image']}_{item['type']}"
            if key in baseline_data:
                merged.append({
                    "image": item['image'],
                    "type": item['type'],
                    "prompt": item['prompt'],
                    "ground_truth": item['ground_truth'],
                    "baseline_pred": baseline_data[key],
                    "experimental_pred": item['prediction']
                })
    return merged

def main():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge Evaluation for MoE Ablation Studies")
    parser.add_argument("--test_type", type=str, required=True, choices=["base_vs_expert", "monolithic_vs_expert", "solo_vs_shared_expert"])
    parser.add_argument("--baseline_file", type=str, required=True, help="Path to the baseline JSONL (e.g., base model, monolithic, or solo expert)")
    parser.add_argument("--experimental_file", type=str, required=True, help="Path to the experimental JSONL (e.g., MoE expert, shared+expert)")
    parser.add_argument("--output_csv", type=str, default="judge_scores.csv")
    parser.add_argument("--model", type=str, default="openai/gpt-4o", help="OpenRouter model id for the judge")
    args = parser.parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("OPENROUTER_API_KEY is not set. Add it to your .env file.")
        return

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    print(f"Merging files for test: {args.test_type.upper()}")
    merged_data = merge_results(args.baseline_file, args.experimental_file)
    print(f"Found {len(merged_data)} matching samples to evaluate.")

    if len(merged_data) == 0:
        print("No matching samples found. Check your file paths!")
        return

    results = []
    exp_wins = 0
    base_wins = 0
    ties = 0

    print(f"\nStarting LLM Evaluation via OpenRouter ({args.model})...")
    
    for item in tqdm(merged_data):
        # BLIND A/B TESTING (Randomize positions)
        is_experimental_a = random.choice([True, False])
        
        if is_experimental_a:
            cand_a = item['experimental_pred']
            cand_b = item['baseline_pred']
        else:
            cand_a = item['baseline_pred']
            cand_b = item['experimental_pred']

        user_content = get_judge_prompt(item['prompt'], item['ground_truth'], cand_a, cand_b)
        system_content = PROMPTS[args.test_type]

        # CALL THE API
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                extra_headers={"X-Title": "llm-as-judge"},
            )
            
            # PARSE RESULTS
            evaluation = json.loads(response.choices[0].message.content)
            winner_token = evaluation.get("winner", "Tie").strip().upper()
            
            # De-anonymize the winner
            if winner_token == "A":
                actual_winner = "Experimental" if is_experimental_a else "Baseline"
            elif winner_token == "B":
                actual_winner = "Baseline" if is_experimental_a else "Experimental"
            else:
                actual_winner = "Tie"

            # Track stats
            if actual_winner == "Experimental": exp_wins += 1
            elif actual_winner == "Baseline": base_wins += 1
            else: ties += 1

            results.append({
                "image": item['image'],
                "type": item['type'],
                "experimental_was_a": is_experimental_a,
                "winner": actual_winner,
                "reasoning": evaluation.get("reasoning", "")
            })

        except Exception as e:
            print(f"API Error on image {item['image']}: {e}")
            time.sleep(2) # Back off if rate limited

    # SAVE AND PRINT REPORT
    with open(args.output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["image", "type", "experimental_was_a", "winner", "reasoning"])
        writer.writeheader()
        writer.writerows(results)

    total = len(results)
    print("\n" + "="*60)
    print(f"FINAL EVALUATION REPORT: {args.test_type.upper()}")
    print("="*60)
    if total == 0:
        print("Every API call failed, so there is nothing to report.")
        return
    print(f"Total Evaluated:   {total}")
    print(f"Experimental Wins: {exp_wins} ({(exp_wins/total)*100:.1f}%)")
    print(f"Baseline Wins:     {base_wins} ({(base_wins/total)*100:.1f}%)")
    print(f"Ties:              {ties} ({(ties/total)*100:.1f}%)")
    print(f"\nFull breakdown saved to {args.output_csv}")

if __name__ == "__main__":
    main()