# Benchmarks

`run_benchmark.py` scores the system on two multiple-choice benchmarks, Q-Bench and PhotoBench. It replaces the earlier `qbench.py` / `qbench_base.py` / `photobench.py` / `photobench_base.py` scripts - the same four runs are now two flags.

Install the package first (`pip install -e .`); the commands below are the console entry points it provides.

## How scoring works

Each item is an image, a question, and up to four candidate answers. For every candidate the script builds the full conversation (prompt + candidate as the assistant turn), masks the prompt tokens with `-100` so only the candidate contributes to the loss, and takes `exp(loss)` as its perplexity. The candidate with the **lowest** perplexity is the model's answer. Nothing is generated, so the run is deterministic.

An item that produces a `NaN` loss scores as infinite perplexity and simply loses.

## The two choices

```bash
semolora-benchmark --benchmark <qbench|photobench> --mode <base|experts>
```

| `--mode` | What runs |
| --- | --- |
| `base` | Raw Qwen3-VL-8B. No router, no adapters. Every item is scored under the shared prompt, as a single `base_model` route. This is the untuned baseline. |
| `experts` | The full system: the router reads the question and the image, picks one of the four experts, and that expert's weighted adapter scores the candidates. |

| `--benchmark` | Data file (default) | Candidate handling |
| --- | --- | --- |
| `qbench` | `benchmarks/QBench_v1_routed_cleaned.json` | Drops `"N/A"` options and remaps the ground-truth index. Predictions are logged as candidate text. |
| `photobench` | `benchmarks/PhotoBench_v1_routed.json` | Keeps all four options. Predictions are logged as letters (`A`-`D`). |

`--benchmark` is required and has no default - the two datasets score differently, so a wrong guess would produce plausible but meaningless numbers.

Both JSON files must be present in `benchmarks/`. Each item needs `local_image_path`, `question`, `candidates`, and `correct_ans`; the image paths inside are absolute, so they have to resolve on the machine running the benchmark.

## The four runs

```bash
# Baselines
semolora-benchmark --benchmark qbench     --mode base
semolora-benchmark --benchmark photobench --mode base

# Full system, router in front
semolora-benchmark --benchmark qbench     --mode experts
semolora-benchmark --benchmark photobench --mode experts
```


## Requirements for `experts` mode

- **Adapters.** `--shared_adapter_path` (default `output/shared/qwen3_vl_lora_shared`) plus one per expert at `<checkpoint_dir>/<expert>/qwen3_vl_lora_<expert>`, with `--checkpoint_dir` defaulting to `outputv2_mvp`. Each expert is combined with the shared adapter at weights `[0.5, 1.5]` using `combination_type="cat"`. An expert that fails to load is reported and skipped; items routed to it fall back to the shared adapter.
- **Router weights.** `--text_router_weights` (default `text_router_best.pt`) and `--multimodal_router_weights` (default `output/multimodal_router/best_clip_router_weights.pt`), produced by the scripts in `src/semolora/router/`.

Use `--routers` to pick which routers to run - `--routers multimodal` scores only the multimodal one. Both run by default, each as its own route, so a single pass gives you both numbers over identical items.

`--include_precomputed` additionally scores the `text_router` / `multimodal_router` fields already stored in the benchmark JSON, as the routes `precomputed_text_router` and `precomputed_multimodal_router`. Use it to reproduce earlier results, or to diff live routing against the stored assignments in one run.

## Output

Progress streams to a JSONL log, one line per item, flushed immediately. Defaults per benchmark and mode:

| | `base` | `experts` |
| --- | --- | --- |
| qbench | `benchmark_progress_qbench_base.jsonl` | `benchmark_progress_qbench.jsonl` |
| photobench | `benchmark_progress_log_base.jsonl` | `benchmark_progress_log.jsonl` |

Override with `--output_log_file`. Each line carries `image_path`, `question`, `ground_truth`, and per route a `{route}_pred` and `{route}_correct`; in `experts` mode also `{route}_expert`, the expert the router chose - that field is what you audit routing quality with, separately from answer accuracy.

Accuracy per route is printed at the end.

## Resuming

The log is opened in append mode and any `image_path` already in it is skipped, so an interrupted run picks up where it stopped - just re-run the same command. Metrics from the existing lines are folded back in, and routes missing from older lines are ignored rather than crashing the load.

The flip side: **use a fresh `--output_log_file` when you change `--routers`, the adapters, or the router weights.** Otherwise the run resumes over items scored under the old configuration and the totals mix two different systems.

## Dependencies

The same environment the training and evaluation scripts use (`requirements.txt`), plus the router's backbones, which are downloaded on first use:

- `distilbert-base-uncased` for the text router
- `openai/clip-vit-base-patch32` for the multimodal router
