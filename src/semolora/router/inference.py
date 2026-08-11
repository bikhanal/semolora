"""Inference-time wrappers for the trained routers.

The router is the first stage of the system: a user supplies a prompt and an
image, the router decides which of the four experts the request is about, and
that expert's adapter generates the critique.

Model definitions live in router/models.py, shared with the training and test
scripts, so a checkpoint always loads into the architecture that produced it.
"""

import torch
from transformers import AutoTokenizer, CLIPProcessor

from semolora.router.models import (
    CLIP_BACKBONE,
    EXPERT_LABELS,
    TEXT_BACKBONE,
    CLIPMultimodalRouter,
    TextRouter,
    default_device,
)


# ==========================================
# INFERENCE WRAPPERS
# ==========================================
class TextRouterInference:
    """Routes on the prompt alone. `image` is accepted and ignored."""

    name = "text_router"

    def __init__(self, weights_path, device=None, backbone=TEXT_BACKBONE, max_len=128):
        self.device = device or default_device()
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(backbone)
        self.model = TextRouter(backbone=backbone).to(self.device)
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()

    @torch.no_grad()
    def predict(self, prompt, image=None):
        enc = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(enc["input_ids"], enc["attention_mask"])
        return EXPERT_LABELS[logits.argmax(dim=-1).item()]


class MultimodalRouterInference:
    """Routes on the prompt and the image together."""

    name = "multimodal_router"

    def __init__(self, weights_path, device=None, clip_model_name=CLIP_BACKBONE):
        self.device = device or default_device()
        self.processor = CLIPProcessor.from_pretrained(clip_model_name, use_fast=True)
        self.model = CLIPMultimodalRouter(clip_model_name=clip_model_name).to(self.device)
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()

    @torch.no_grad()
    def predict(self, prompt, image=None):
        if image is None:
            raise ValueError("The multimodal router requires an image.")

        proc = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=77,
        ).to(self.device)

        logits = self.model(
            proc["input_ids"], proc["attention_mask"], proc["pixel_values"]
        )
        return EXPERT_LABELS[logits.argmax(dim=-1).item()]


def load_routers(text_weights=None, multimodal_weights=None, device=None):
    """Builds the requested routers, keyed by the name used in benchmark output."""
    device = device or default_device()
    routers = {}

    if text_weights:
        print(f"Loading text router from {text_weights}")
        routers["text_router"] = TextRouterInference(text_weights, device=device)

    if multimodal_weights:
        print(f"Loading multimodal router from {multimodal_weights}")
        routers["multimodal_router"] = MultimodalRouterInference(
            multimodal_weights, device=device
        )

    return routers
