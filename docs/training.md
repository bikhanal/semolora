# Training the experts

One LoRA adapter per critique type, all over the same frozen `unsloth/Qwen3-VL-8B-Instruct` backbone. Install the package first (`pip install -e .`); the commands below are the console entry points it provides.

## One expert

```bash
semolora-train \
    --train_file data/train_composition.jsonl \
    --val_file data/val_composition.jsonl \
    --critique_type composition \
    --output_dir output
```

`--critique_type` selects both the prompt the expert is trained under (from `semolora.prompts`) and the output subdirectory. Valid values: `shared`, `composition`, `lighting`, `technical`, `combined`.

The adapter lands at `<output_dir>/<critique_type>/qwen3_vl_lora_<critique_type>`, which is the layout `semolora-evaluate` and `semolora-benchmark` expect. Training statistics are written next to it as `trainer_stats_<critique_type>.json`.

Repeat for each expert. `combined` trains a single monolithic adapter over all critique types at once - that is the ablation baseline the expert mixture is compared against, not part of the deployed system.

## Hyperparameters

Defaults reproduce the thesis runs: rank 32, alpha 16, dropout 0.05, 3 epochs, LR 2e-4, linear schedule, `adamw_8bit`, gradient accumulation 4, bf16 where supported. All are flags:

- `--rank`, `--lora_alpha`, `--lora_dropout` - adapter capacity.
- `--epochs`, `--learning_rate`, `--batch_size` - optimisation. The shared expert was originally trained longer and wider (`--rank 64 --epochs 5`); pass those explicitly if you want that configuration.
- `--eval_steps` - evaluation and checkpoint interval, default 500. Also drives `save_steps`; the best checkpoint by `eval_loss` is reloaded at the end.
- `--num_train_samples` / `--num_val_samples` - cap the split size, useful for smoke tests.
- `--max_seq_length` - passed through to the trainer only when set.
- `--seed` - default 3407, applied to Python, NumPy, Torch, CUDA, and the data sampler.

Vision layers, language layers, attention, and MLP modules are all adapted (`finetune_*_layers=True`).

## Orthogonality penalty

The experts are meant to occupy different directions in weight space. `--reference_adapter_dirs` points at already-trained adapters; during training the loss gains a penalty equal to the mean absolute cosine similarity between this adapter's reconstructed update and each reference's, scaled by `--ortho_weight`:

```bash
semolora-train \
    --train_file data/train_technical.jsonl \
    --val_file data/val_technical.jsonl \
    --critique_type technical \
    --output_dir output \
    --reference_adapter_dirs output/composition/qwen3_vl_lora_composition \
                             output/lighting/qwen3_vl_lora_lighting \
    --ortho_weight 0.1
```

Two consequences worth stating in a write-up: the penalty only constrains an expert against those trained *before* it, so **training order matters**; and with no `--reference_adapter_dirs` the penalty term is skipped entirely and training is plain SFT.

Measure the result with `semolora-disentanglement` (see [evaluation.md](evaluation.md)) - it reports the mean absolute cosine similarity between each pair of finished adapters, which is the quantity the penalty is trying to push toward zero.

## Building on the shared expert

`--shared_adapter_path` merges an existing adapter into the base model before the new one is attached, so the new expert learns on top of it rather than beside it. Left unset, each expert is trained directly on the base model and the shared adapter is instead blended in at inference time (weights `[0.5, 1.5]`, `combination_type="cat"`).

The two are alternatives, not steps: choose one and be explicit about which in the write-up, because they produce different adapters.

## Input format

JSONL, one object per line, as produced by `semolora-split`:

```json
{"image": "/path/to/image.jpg", "text": "the ground-truth critique", "critique_type": "composition"}
```

`critique_type` inside the file is not used during training - the `--critique_type` flag governs. Images are loaded per batch; an unreadable image is reported and its sample is dropped.
