import argparse
import json
import numpy as np
from bert_score import BERTScorer
from sentence_transformers import SentenceTransformer, util
from rouge_score import rouge_scorer
import scipy.stats as stats

def load_and_merge_data(base_file, expert_file):
    """Merges base and expert results so we can compare them side-by-side."""
    base_data = {}
    with open(base_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            key = f"{item['image']}_{item['type']}"
            base_data[key] = item['prediction']

    merged = []
    with open(expert_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            key = f"{item['image']}_{item['type']}"
            if key in base_data:
                merged.append({
                    "ground_truth": item['ground_truth'],
                    "base_pred": base_data[key],
                    "expert_pred": item['prediction']
                })
    return merged

def report_stats(name, base_scores, exp_scores):
    base_scores = np.array(base_scores)
    exp_scores = np.array(exp_scores)
    n = len(base_scores)

    # Mean and Std
    mean_b, std_b = np.mean(base_scores), np.std(base_scores, ddof=1)
    mean_e, std_e = np.mean(exp_scores), np.std(exp_scores, ddof=1)

    # 95% Confidence Intervals
    ci_b = stats.t.interval(0.95, n-1, loc=mean_b, scale=stats.sem(base_scores))
    ci_e = stats.t.interval(0.95, n-1, loc=mean_e, scale=stats.sem(exp_scores))

    # Paired Student's t-test for significance
    t_stat, p_val = stats.ttest_rel(base_scores, exp_scores)
    # Wilcoxon signed-rank test (non-parametric, robust to non-normal distributions)
    w_stat, w_p_val = stats.wilcoxon(base_scores, exp_scores)

    print(f"\n=> {name}")
    print(f"   Base:   {mean_b:.4f} ± {std_b:.4f}  95% CI [{ci_b[0]:.4f}, {ci_b[1]:.4f}]")
    print(f"   Expert: {mean_e:.4f} ± {std_e:.4f}  95% CI [{ci_e[0]:.4f}, {ci_e[1]:.4f}]")
    significance = "*** (p < 0.001)" if w_p_val < 0.001 else "** (p < 0.01)" if w_p_val < 0.01 else "* (p < 0.05)" if w_p_val < 0.05 else "ns (Not Significant)"
    print(f"   T-test p-value: {p_val:.4e} | Wilcoxon p-value: {w_p_val:.4e} -> {significance}")

def main():
    parser = argparse.ArgumentParser(description="Semantic metrics with significance testing (base vs expert)")
    parser.add_argument("--base_file", type=str, required=True, help="Path to the base model results JSONL")
    parser.add_argument("--expert_file", type=str, required=True, help="Path to the expert results JSONL")
    args = parser.parse_args()

    print("Loading data...")
    data = load_and_merge_data(args.base_file, args.expert_file)

    if not data:
        print("No overlapping samples between the two files. Check your paths.")
        return

    ground_truths = [item['ground_truth'] for item in data]
    base_preds = [item['base_pred'] for item in data]
    expert_preds = [item['expert_pred'] for item in data]

    print(f"Found {len(data)} samples. Starting evaluation...\n")

    # ==========================================
    # 1. BERTScore Evaluation
    # ==========================================
    print("Calculating BERTScore (This takes a moment on GPU)...")
    # Using microsoft/deberta-xlarge-mnli is highly recommended for academic BERTScore
    scorer = BERTScorer(lang="en", rescale_with_baseline=True)

    print("   -> Scoring Base Model...")
    _, _, F1_base = scorer.score(base_preds, ground_truths)

    print("   -> Scoring Expert Model...")
    _, _, F1_exp = scorer.score(expert_preds, ground_truths)

    # ==========================================
    # 2. Sentence-BERT (Cosine Similarity)
    # ==========================================
    print("\nCalculating SBERT Cosine Similarity...")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

    # Encode everything into vectors
    gt_embeddings = sbert_model.encode(ground_truths, convert_to_tensor=True)
    base_embeddings = sbert_model.encode(base_preds, convert_to_tensor=True)
    exp_embeddings = sbert_model.encode(expert_preds, convert_to_tensor=True)

    # Calculate diagonal cosine similarities
    base_cosine = util.cos_sim(gt_embeddings, base_embeddings).diag()
    exp_cosine = util.cos_sim(gt_embeddings, exp_embeddings).diag()

    # ==========================================
    # 3. ROUGE-L Evaluation
    # ==========================================
    print("\nCalculating ROUGE-L...")
    scorer_rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

    base_rougeL = [scorer_rouge.score(gt, pred)['rougeL'].fmeasure for gt, pred in zip(ground_truths, base_preds)]
    exp_rougeL = [scorer_rouge.score(gt, pred)['rougeL'].fmeasure for gt, pred in zip(ground_truths, expert_preds)]

    # ==========================================
    # 4. Print the Final Report
    # ==========================================
    print("\n" + "="*50)
    print("SEMANTIC EVALUATION REPORT WITH SIGNIFICANCE TESTING")
    print("="*50)

    # Note: Using .cpu().numpy() in case using tensors for BERTScore/SBERT
    try:
        F1_base_np = F1_base.cpu().numpy()
        F1_exp_np = F1_exp.cpu().numpy()
        base_cosine_np = base_cosine.cpu().numpy()
        exp_cosine_np = exp_cosine.cpu().numpy()
    except AttributeError:
        F1_base_np = np.array(F1_base)
        F1_exp_np = np.array(F1_exp)
        base_cosine_np = np.array(base_cosine)
        exp_cosine_np = np.array(exp_cosine)

    report_stats("BERTScore F1", F1_base_np, F1_exp_np)
    report_stats("SBERT Cosine Similarity", base_cosine_np, exp_cosine_np)
    report_stats("ROUGE-L F1", base_rougeL, exp_rougeL)

    print("\n" + "="*50)

if __name__ == "__main__":
    main()
