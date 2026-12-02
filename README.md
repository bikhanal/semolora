# SE-MoLoRA

**From General Description to Expert Critique: Modular LoRA Adapters for Domain-Specific Photographic Assessment**

<p align="center">
  <strong><a href="https://bikhanal.github.io/semolora/">Project page</a></strong>
  &nbsp;|&nbsp;
  <strong><a href="https://arxiv.org/pdf/2608.17514">Paper (PDF)</a></strong>
  &nbsp;|&nbsp;
  <strong><a href="https://arxiv.org/abs/2608.17514">arXiv</a></strong>
</p>

Accepted at the 42nd ACM/SIGAPP Symposium on Applied Computing (ACM SAC 2027) as a regular paper in the Machine Learning and its Applications track.

Reference implementation for a master's thesis. A general vision-language model asked to critique a photograph tends to produce one undifferentiated paragraph that mixes framing, light, and optics. SeMoLoRA splits the task into four specialists, each a LoRA adapter over the same frozen Qwen3-VL-8B backbone, and puts a small learned router in front to decide which one a request belongs to.

<p align="center">
  <img src="https://bikhanal.github.io/semolora/static/images/architecture.png" alt="SeMoLoRA architecture">
</p>

| Expert | Persona it was distilled under |
| --- | --- |
| `shared` | Dry, factual description of subject and setting. No aesthetic judgment. |
| `composition` | Framing, geometry, rule of thirds, leading lines, perspective. |
| `lighting` | Exposure, contrast, colour grading, white balance. |
| `technical` | Focal sharpness, ISO noise, lens distortion, shutter artifacts. |

The separation is deliberate and measurable: the four critique styles are generated with disjoint personas, an optional orthogonality penalty pushes each expert's weight update away from the others during training, and `semolora-disentanglement` reports how orthogonal the learned adapters actually ended up.

## Install

```bash
git clone https://github.com/bikhanal/semolora.git
cd semolora
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[data,eval]"     # or just `pip install -e .` for train/inference only
```

Requires Python 3.10+ and a CUDA GPU for anything that touches the 8B backbone. The data and evaluation stages call external APIs; copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY` (critique distillation) and `OPENROUTER_API_KEY` (LLM-as-judge).

## Pipeline

Four stages, each documented in `docs/`:

| Stage | What it does | Docs |
| --- | --- | --- |
| **1. Data** | Scrape RPCD, distill four disentangled critiques per image with Claude, split into per-expert and router training files | [docs/data.md](docs/data.md) |
| **2. Train** | Fine-tune one LoRA expert per critique type; train the two routers | [docs/training.md](docs/training.md), [docs/router.md](docs/router.md) |
| **3. Generate** | Run the system over a test set and write predictions | [docs/evaluation.md](docs/evaluation.md) |
| **4. Score** | Semantic metrics with significance tests, LLM-as-judge, adapter disentanglement, multiple-choice benchmarks | [docs/evaluation.md](docs/evaluation.md), [docs/benchmarks.md](docs/benchmarks.md) |

A minimal end-to-end path, assuming you already have the distilled critiques:

```bash
# Split into per-expert training files
semolora-split --input distilled_critiques.pkl --output data --include-combined

# Train one expert (repeat for lighting, technical, shared)
semolora-train --train_file data/train_composition.jsonl \
               --val_file data/val_composition.jsonl \
               --critique_type composition --output_dir output

# Train the router that sits in front of them
semolora-router-data --input distilled_critiques.pkl --output data
semolora-train-router-multimodal --train data/prompt_router_train.jsonl \
                                 --val data/prompt_router_val.jsonl \
                                 --image_root /path/to/images

# Generate critiques through the full system
semolora-evaluate --mode experts --test_file data/test_composition.jsonl --checkpoint_dir output

# Score against the base model
semolora-metrics --base_file evaluation_results_base.jsonl \
                 --expert_file evaluation_results_experts.jsonl
```

Every entry point is also runnable as a module, e.g. `python -m semolora.train.train`.

## Layout

```
src/semolora/
├── data/          RPCD preparation, Claude distillation, expert + router splits
├── prompts/       The four expert personas used at train and inference time
├── train/         Expert LoRA training (train.py) and generation (evaluate.py)
├── router/        Shared model/dataset definitions, training, testing, inference
├── benchmarks/    Q-Bench and PhotoBench, base and routed
└── evaluations/   Semantic metrics, LLM-as-judge, adapter disentanglement
docs/              One guide per pipeline stage
```

`router/models.py` is the single definition of both router architectures - training, testing, and inference all import it, so a checkpoint always loads into the architecture that produced it.

## Reproducing the thesis results

Three configurations are compared, all through the same code path:

| Configuration | Command |
| --- | --- |
| Base model, no adaptation | `semolora-evaluate --mode base` |
| Monolithic adapter, all critique types in one | `semolora-evaluate --mode combined` |
| Router + expert mixture | `semolora-evaluate --mode experts` |

and on the multiple-choice benchmarks:

```bash
semolora-benchmark --benchmark qbench     --mode base
semolora-benchmark --benchmark qbench     --mode experts
semolora-benchmark --benchmark photobench --mode base
semolora-benchmark --benchmark photobench --mode experts
```

Seeds are fixed (`--seed 3407` for training, `42` for the splits) and generation defaults to `--temperature 0.0`, so runs are reproducible given the same checkpoints. Note that `--split` ratios and seeds must match across experts for the per-expert test sets to be comparable.

## Data availability

Neither the source data nor the derived artifacts are in this repository:

- **RPCD** (Reddit Photo Critique Dataset) is access-gated. Request it from ETH Zürich's Media Technology Center via [their form](https://form.jotform.com/231873787831368), then follow [docs/data.md](docs/data.md) for the expected layout.
- **Distilled critiques** are regenerated by running the distillation stage against your own Claude API key. Expect a real token bill; the script reports usage and estimated cost.
- **Q-Bench and PhotoBench** routed JSON files are expected at `benchmarks/` at runtime; see [docs/benchmarks.md](docs/benchmarks.md) for the required fields.
- **Checkpoints** (LoRA adapters, router weights) are not distributed here.

## Known limitations

- The distillation script implements only the *reprocess-failed* pass; the script that produced the initial critique set and its error log is not part of this repository. See the note in [docs/data.md](docs/data.md).
- The orthogonality penalty (`--ortho_weight`) is applied against reference adapters loaded from disk, so it only constrains experts trained *after* the ones it is pointed at; training order matters.
- Router accuracy bounds the whole system: a misrouted request is answered by the wrong specialist, and the benchmarks report routing decisions (`{route}_expert`) separately from answer accuracy so the two failure modes can be told apart.

## Acknowledgements

`src/semolora/data/prepare_dataset.py` is adapted from [Aestheval](https://github.com/mediatechnologycenter/Aestheval) by ETH Zürich's Media Technology Center, the authors of RPCD; the original attribution is retained at the top of that file. Expert fine-tuning uses [Unsloth](https://github.com/unslothai/unsloth) over Qwen3-VL-8B-Instruct, and the critique distillation uses Anthropic's Claude.

## License

MIT - see [LICENSE](LICENSE). Note that this covers the code only; RPCD and the benchmark datasets carry their own terms.
