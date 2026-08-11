# The router

Stage one of the system. A user supplies a prompt and an image; the router decides which of the four experts the request belongs to, and that expert's adapter answers. Two variants are trained and compared:

| Router | Backbone | Sees | Trained parameters |
| --- | --- | --- | --- |
| Text | `distilbert-base-uncased` | The prompt only | Whole encoder + linear head |
| Multimodal | `openai/clip-vit-base-patch32` | Prompt and image | Classification head only; CLIP is frozen |

Both emit one of four labels, in this fixed order: `0 = shared, 1 = composition, 2 = lighting, 3 = technical`. The order is set by `EXPERT_LABELS` in `src/semolora/router/models.py` and matched by `src/semolora/data/router_data.py` - changing one without the other silently mislabels everything.

## Training data

`semolora-router-data` (see [data.md](data.md)) writes `prompt_router_{train,val,test}.jsonl`. Each record is emitted **twice**, tagged `router_target: "text_only"` and `router_target: "multimodal"`, so a single set of files trains both routers on identical items and identical splits - which is what makes their benchmark scores a clean ablation of adding the image.

Each dataset keeps only the rows matching its tag, reports how many it kept, and raises if none match rather than training on an empty set.

## Training

```bash
semolora-train-router-text \
    --train data/prompt_router_train.jsonl \
    --val data/prompt_router_val.jsonl \
    --output text_router_best.pt

semolora-train-router-multimodal \
    --train data/prompt_router_train.jsonl \
    --val data/prompt_router_val.jsonl \
    --image_root /path/to/RPCD/photocritique/images \
    --output output/multimodal_router/best_clip_router_weights.pt
```

The defaults are the paths the inference layer and the benchmarks assume, so you can omit `--output` unless you are running a sweep.

Both save the best checkpoint by validation loss and stop early after `--patience` evaluations without improvement. The text router evaluates once per epoch; the multimodal router evaluates every `--eval_steps` batches (default 50), since its head converges quickly.

Two details specific to the multimodal router:

- **Class weights** `[0.5, 1.5, 1.5, 1.5]` penalise defaulting to `shared`, which is otherwise the easy majority answer.
- **Modality dropout**: `--dropout_rate` (default 0.20) replaces that fraction of training prompts with a generic one ("Critique this photo."), forcing the head to use the image rather than keying on prompt wording alone.

`--image_root` is where images are looked up by filename; a record whose image cannot be loaded falls back to a blank image and says so (capped at five messages per worker). Blank images silently degrade accuracy, so treat any such message as a configuration error rather than noise.

## Testing

```bash
semolora-test-router-text --test data/prompt_router_test.jsonl
semolora-test-router-multimodal --test data/prompt_router_test.jsonl --image_root /path/to/images
```

Each prints accuracy and a per-expert classification report labelled with the expert names.

## Inference

`semolora.router.inference` wraps both routers behind one call:

```python
from semolora.router.inference import load_routers

routers = load_routers(
    text_weights="text_router_best.pt",
    multimodal_weights="output/multimodal_router/best_clip_router_weights.pt",
)
expert = routers["multimodal_router"].predict(prompt, image)   # -> "composition"
```

`predict(prompt, image)` has the same signature for both; the text router accepts and ignores the image. `load_routers` builds only the routers whose weights you pass.

This is what `semolora-benchmark --mode experts` calls per item before selecting an adapter, and it is the entry point to use when serving the system.

## Architecture definitions

`src/semolora/router/models.py` is the single definition of both `nn.Module`s. Training, testing, and inference all import from it, so a checkpoint always loads into the architecture that produced it. The attribute names (`encoder`, `clip`, `classifier`) are what saved `state_dict`s are keyed on - renaming them invalidates every existing checkpoint.
