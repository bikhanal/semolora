# Data

The training data is built in three stages:

1. **Scrape and clean** the r/photocritique posts from RPCD into a dataframe of images plus their critique comments (`src/semolora/data/prepare_dataset.py`).
2. **Distill** the noisy comments into four disentangled critiques per image with Claude (`llm_distillation.py`).
3. **Split** the distilled critiques into per-expert train/val/test JSONL files (`split_dataset.py`).

Install the package first (`pip install -e .`); the commands below are the console entry points it provides.

## Getting RPCD

The source data is the Reddit Photo Critique Dataset (RPCD), released by the Media Technology Center at ETH Zürich. It is not a public download - request access by filling in their form:

https://form.jotform.com/231873787831368

They reply with a download link. Fetch the archive, extract it, and point stage 1 at the directory that contains the `photocritique/` folder. `prepare_dataset.py` expects this layout:

```
data/RPCD/
└── photocritique/
    ├── <submissions>.csv        # one or more submission dumps
    ├── comments/
    │   └── <submissions>/       # one folder per submission CSV, named after it
    │       └── <id>-comments.csv
    └── images/
        └── .../                 # image files, nested
```

The `comments/` subfolder name has to match the submission CSV's basename - that pairing is how `read_comments_file` finds a post's comments. Images are matched by submission id appearing in the file path, so keep whatever nesting the archive ships with.

Only the `photocritique` subreddit is used; `prepare_dataset.py` hardcodes it in `subreddits`, and the images the dataset ships are for that subreddit only.

The archive is large and stage 1 reads all of it, so put it somewhere with room to spare rather than inside the repo. Any path works - pass it with `--reddit_dir`.

## Stage 1: Prepare the RPCD dataframe

Adapted from [Aestheval](https://github.com/mediatechnologycenter/Aestheval). Expects the raw RPCD dump laid out as `<reddit_dir>/photocritique/` with submission CSVs, a `comments/` directory, and an `images/` directory.

```bash
semolora-prepare-rpcd --reddit_dir data/RPCD
```

It keeps only first-level comments (the actual critiques), drops bot/deleted/removed text, and filters out posts with a missing or corrupt image or with a longest edge under 256px. Outputs, all written next to the input under `--reddit_dir`:

- `reddit_photocritique_posts.pkl` - all posts with the derived columns
- `image_and_comments_reddit_dataset.pkl` - only posts with both a good image and comments (this is the file stage 2 consumes)
- `raw_reddit_photocritique_comments.csv`, `processed_reddit_dataset.pkl`, `reddit_photocritique_image_comments.json`

Pass `--only_predictions` to skip the CSV loading and reuse an existing `reddit_photocritique_posts.pkl`.

This one takes a while. It must be run as a script, not imported - it uses module-level globals set in `__main__`.

## Stage 2: Distill the critiques

Each post's raw comments go to Claude, which synthesizes them into a JSON object with four fields, each written in a deliberately different voice so the experts stay disentangled:

| Field | Persona |
| --- | --- |
| `shared_critique` | Dry, factual description. No aesthetic judgment. |
| `composition_critique` | Framing, geometry, perspective. |
| `lighting_color_critique` | Exposure, contrast, color grading. |
| `technical_critique` | Focus, noise, lens and sensor artifacts. |

A category that the comments never mention comes back as `null`, which is why the per-expert splits in stage 3 have different sizes.

Needs `ANTHROPIC_API_KEY` in a `.env` file at the repository root (see `.env.example`).

**Note:** `llm_distillation.py` currently implements only the *reprocess* pass - it reads an error log from a previous distillation run and retries the images that failed. The script that produces the initial `distilled_critiques_*.pkl` and its error log is not in this repository. Keep a copy of whatever produced them, or the first pass has to be rebuilt from the same building blocks (`build_prompt`, `generate_content`, `parse_json_response`, `process_single_post`).

```bash
semolora-distill \
    --original-dataset data/RPCD/image_and_comments_reddit_dataset.pkl \
    --error-log output/distillation_errors.log \
    --successful-results output/distilled_critiques_claude.pkl \
    --output output/reprocessed \
    --max-concurrent 100
```

Useful flags:

- `--error-types json api` - only retry one class of failure (default: all).
- `--max-retries` - attempts per image for JSON parsing failures (default 5). API errors are not retried at this level; `generate_content` already backs off exponentially.
- `--model` - defaults to `claude-sonnet-4-20250514`, which is deprecated. Use `claude-sonnet-5` for new runs. The cost summary the script prints hardcodes $3 / $15 per million input / output tokens, the standard Sonnet-tier rate - if you switch models or a promotional rate applies, that figure is an estimate only.

Outputs in `--output`: `reprocessed_critiques.{pkl,json,csv}`, `token_usage_stats.json`, and a fresh `reprocess_errors.log`. When `--successful-results` is given it also merges the recovered rows into `distilled_critiques_claude_complete.{pkl,json,csv}` - that merged file is the input to stage 3.

## Stage 3: Split into training files

Turns the distilled dataframe into the JSONL files `src/semolora/train/train.py` and `src/semolora/train/evaluate.py` consume.

```bash
semolora-split \
    --input output/distilled_critiques_claude_complete.pkl \
    --output data \
    --image-base-path /path/to/RPCD/photocritique/images \
    --include-combined
```

Accepts `.pkl`, `.json`, or `.csv`. The input needs an `image_path` column plus the four `*_critique` columns from stage 2.

Writes `{train,val,test}_{shared,composition,lighting,technical}.jsonl`, one record per line:

```json
{"image": "...", "text": "...", "critique_type": "composition"}
```

Each critique type is split independently, so an image can appear in `train_shared.jsonl` and `test_lighting.jsonl`. Splits are only comparable across experts if you use the same `--random-seed`.

Useful flags:

- `--include-combined` - also writes `*_combined.jsonl`, all available critiques for an image concatenated in the order shared, composition, lighting, technical. This is what the `combined` monolithic baseline trains on. Change the joiner with `--combined-separator`.
- `--image-base-path` / `--strip-prefix` - rewrite image paths. Distillation records absolute paths from whatever machine it ran on; strip that root and prepend the one where training will run.
- `--min-length` - drop critiques shorter than N characters (default 10).
- `--train-ratio` / `--val-ratio` / `--test-ratio` - must sum to 1.0 (default 0.8 / 0.1 / 0.1).
- `--random-seed` - default 42.
- `--format` - `basic` (default) is the shape the training script expects. `openai`, `anthropic`, and `custom` exist for exporting elsewhere; don't use them for this repo's training runs.

The script prints how many critiques of each type were valid vs null, how the availability patterns break down, and the per-file record counts.

## Dependencies

Beyond `requirements.txt`:

```bash
pip install configargparse pandas scikit-learn anthropic python-dotenv tqdm
```
