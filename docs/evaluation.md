# Evaluation

Evaluation happens in two stages:

1. **Generate predictions** with `src/semolora/train/evaluate.py` - runs the model over a test set and writes one JSONL file per configuration.
2. **Score them** with the scripts in this folder - compare two prediction files against each other, or inspect the adapter weights directly.

Install the package first (`pip install -e .`); the commands below are the console entry points it provides.

## Stage 1: Generate predictions

```bash
semolora-evaluate --mode <base|combined|experts> --test_file data/test_<type>.jsonl
```

| Mode | What it runs | Use it for |
| --- | --- | --- |
| `base` | Raw Qwen3-VL-8B, no adapters | The untuned baseline |
| `combined` | One adapter trained on all critique types | The monolithic baseline |
| `experts` | Shared + per-type expert, blended with `add_weighted_adapter` | The MoLoRA system |

The test file is JSONL with one object per line: `image` (path), `text` (ground truth), and `critique_type` (`shared`, `composition`, `lighting`, or `technical`). The critique type of each sample selects both the prompt and, in `experts` mode, the adapter.

Results are written to `evaluation_results_<mode>.jsonl` unless you pass `--output_file`. Each line contains `image`, `type`, `active_adapters`, `prompt`, `ground_truth`, and `prediction`.

Useful flags:

- `--checkpoint_dir` - root folder holding the adapter subfolders (default `output`). Adapters are looked up at `<checkpoint_dir>/<name>/qwen3_vl_lora_<name>`.
- `--adapter_path` / `--shared_adapter_path` - point at a specific adapter instead of deriving the path.
- `--shared_weight` / `--expert_weight` - the blend in `experts` mode (defaults `0.5` / `1.5`), passed to `add_weighted_adapter` as `weights=[shared, expert]`.
- `--merge_shared` - bake the shared adapter into the base model instead of weighting it; only `--expert_weight` then applies.
- `--combination_type` - `cat` (default), `linear`, `ties`, `dare_ties`, `dare_linear`, or `svd`. `--density` applies to the TIES/DARE variants.
- `--max_samples` - evaluate only the first N samples (default: all).
- `--temperature` - `0.0` (default) is deterministic; anything higher enables sampling.
- `--min_image_tokens` / `--max_image_tokens` - bound the visual tokens per image (multiplied by 28*28 pixels) to stop long images from blowing up the sequence length. `256` / `1024` are reasonable values.


Generate one file per configuration you want to compare, for example:

```bash
# Baseline
semolora-evaluate --mode base \
    --test_file data/test_technical.jsonl \
    --output_file evaluation_results_base_technical.jsonl

# Expert system
semolora-evaluate --mode experts \
    --test_file data/test_technical.jsonl \
    --checkpoint_dir output \
    --output_file evaluation_results_experts_technical.jsonl
```

## Stage 2: Score the predictions

The comparison scripts pair up samples by `image` + `type`, so both files must come from the same test set.

### `automated_metrics.py` - reference-based metrics

Scores both files against the ground truth using BERTScore F1, SBERT cosine similarity, and ROUGE-L, and reports mean, standard deviation, 95% confidence interval, a paired t-test, and a Wilcoxon signed-rank test.

```bash
semolora-metrics \
    --base_file evaluation_results_base_technical.jsonl \
    --expert_file evaluation_results_experts_technical.jsonl
```

Despite the flag names, any two prediction files work - `--base_file` is simply the one reported as "Base".

### `llm_as_judge.py` - pairwise preference

Sends both predictions plus the ground truth to a judge model through OpenRouter in a blind, position-randomised A/B comparison, then writes a per-sample CSV and a win-rate summary.

```bash
semolora-judge \
    --test_type base_vs_expert \
    --baseline_file evaluation_results_base_technical.jsonl \
    --experimental_file evaluation_results_experts_technical.jsonl \
    --output_csv judge_scores_technical.csv
```

`--test_type` picks the judging rubric:

- `base_vs_expert` - penalises verbosity and conversational filler.
- `monolithic_vs_expert` - penalises concept bleed between critique types.
- `solo_vs_shared_expert` - rewards nuance and completeness between two similarly styled candidates.

Needs `OPENROUTER_API_KEY` in a `.env` file at the repository root (see `.env.example`). `--model` defaults to `openai/gpt-4o`.

### `disentanglement.py` - adapter orthogonality

Reads the adapter weights directly, no inference involved. For every LoRA module it reconstructs ΔW = B @ A, takes the principal left singular vector via SVD, and reports the mean absolute cosine similarity for each pair of experts.

```bash
semolora-disentanglement \
    --checkpoint_dir output/no_shared_expert \
    --shared_path output/v1.0/qwen3_vl_lora_shared
```

Values near 0.0 mean the experts learned orthogonal (disentangled) directions; values near 1.0 mean they overlap. This is the measurement that the training-time `--ortho_weight` penalty in `src/semolora/train/train.py` is meant to improve.

## Dependencies

Beyond `requirements.txt`, the scoring scripts need:

```bash
pip install bert-score sentence-transformers rouge-score openai python-dotenv tqdm
```
