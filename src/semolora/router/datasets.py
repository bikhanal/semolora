"""Dataset loading for both routers.

Records come from data/router_data.py as JSONL:

    {"prompt": ..., "image": ..., "label": 0-3, "expert": "composition", ...}

Each dataset keeps only the records whose `router_target` matches, so one file
can hold samples for both routers.
"""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
import PIL

# Tell PIL to ignore massive image sizes and suppress the DecompressionBombWarning
PIL.Image.MAX_IMAGE_PIXELS = None

# Prompts substituted during modality dropout so the router has to use the image
GENERIC_PROMPTS = [
    "Critique this photo.",
    "What's the main problem here?",
    "How can I improve this?",
    "Review this image.",
    "What do you think of this?",
]


def load_records(jsonl_file, router_target):
    """Reads a router JSONL, keeping only rows tagged for this router."""
    kept, total = [], 0

    with open(jsonl_file, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            s = json.loads(line)
            if s.get("router_target") == router_target:
                kept.append(s)

    if not kept:
        raise ValueError(
            f"{jsonl_file}: none of the {total} records have "
            f'router_target == "{router_target}", so there is nothing to load. '
            "Records written by data/router_data.py do not carry a router_target "
            "field - tag them before training."
        )

    print(f"{jsonl_file}: kept {len(kept)}/{total} records for '{router_target}'")
    return kept


class TextRouterDataset(Dataset):
    """Prompt-only samples for the text router."""

    def __init__(self, jsonl_file, tokenizer, max_len=128):
        self.samples = load_records(jsonl_file, "text_only")
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        enc = self.tokenizer(
            s["prompt"],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(s["label"], dtype=torch.long),
        }


class MultimodalRouterDataset(Dataset):
    """Prompt + image samples for the CLIP router.

    During training a fraction of prompts are replaced with a generic one
    (modality dropout) so the router cannot rely on prompt wording alone.
    """

    MAX_IMAGE_WARNINGS = 5

    def __init__(self, jsonl_file, processor, image_root, is_train=False, dropout_rate=0.20):
        self.samples = load_records(jsonl_file, "multimodal")
        self.image_root = Path(image_root)
        self.processor = processor
        self.is_train = is_train
        self.dropout_rate = dropout_rate
        self._image_warnings = 0

    def __len__(self):
        return len(self.samples)

    def resolve_image(self, s):
        """Image path, under whichever key the generator wrote it."""
        for key in ("image_id", "image_path", "image"):
            value = s.get(key)
            if value:
                # The id in the jsonl file is the exact filename
                return self.image_root / Path(value).name
        return None

    def load_image(self, s):
        img_path = self.resolve_image(s)

        if img_path is not None:
            try:
                return Image.open(img_path).convert("RGB")
            except Exception as e:
                reason = f"{img_path}: {e}"
        else:
            reason = f"no image key in record (keys: {sorted(s)})"

        # Fall back to a blank image so batching survives, but say so - a run
        # that silently trains on black squares looks like a modelling problem.
        if self._image_warnings < self.MAX_IMAGE_WARNINGS:
            self._image_warnings += 1
            print(f"Using a blank image, could not load {reason}")
            if self._image_warnings == self.MAX_IMAGE_WARNINGS:
                print("Further image load failures will not be reported.")

        return Image.new("RGB", (224, 224), color="black")

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = self.load_image(s)

        text = s["prompt"]
        # Modality dropout: force the model to rely on the image some of the time
        if self.is_train and random.random() < self.dropout_rate:
            text = random.choice(GENERIC_PROMPTS)

        proc = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=77
        )

        return {
            "input_ids": proc["input_ids"].squeeze(0),
            "attention_mask": proc["attention_mask"].squeeze(0),
            "pixel_values": proc["pixel_values"].squeeze(0),
            "label": torch.tensor(s["label"], dtype=torch.long)
        }
