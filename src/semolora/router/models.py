"""Router model definitions.

Single source of truth for both routers. The training scripts, the test scripts,
and inference all import from here - the attribute names (`encoder`, `clip`,
`classifier`) are what saved state_dicts are keyed on, so they must not drift.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, CLIPModel

# Label order is fixed by the training data (data/router_data.py):
# 0 = shared, 1 = composition, 2 = lighting, 3 = technical
EXPERT_LABELS = ["shared", "composition", "lighting", "technical"]
NUM_LABELS = len(EXPERT_LABELS)

TEXT_BACKBONE = "distilbert-base-uncased"
CLIP_BACKBONE = "openai/clip-vit-base-patch32"

# Down-weights 'shared' so the router is penalised for defaulting to it.
DEFAULT_CLASS_WEIGHTS = [0.5, 1.5, 1.5, 1.5]


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class TextRouter(nn.Module):
    """Routes on the prompt alone: DistilBERT CLS embedding -> linear head."""

    def __init__(self, backbone=TEXT_BACKBONE, num_labels=NUM_LABELS):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        return self.classifier(cls)


class CLIPMultimodalRouter(nn.Module):
    """Routes on prompt + image: frozen CLIP embeddings -> MLP head.

    Only the head is trained, so the backbone is frozen by default; the saved
    state_dict still contains the CLIP weights either way.
    """

    def __init__(self, clip_model_name=CLIP_BACKBONE, num_classes=NUM_LABELS, freeze_backbone=True):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(clip_model_name)

        if freeze_backbone:
            for param in self.clip.parameters():
                param.requires_grad = False

        # CLIP base patch32 outputs 512-dim vectors for both text and image
        hidden_dim = self.clip.config.projection_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, pixel_values):
        # Backbone is frozen, so no gradients are needed through it
        with torch.no_grad():
            image_embeds = self.clip.get_image_features(pixel_values=pixel_values)
            text_embeds = self.clip.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask
            )
            # Normalize embeddings (standard practice for CLIP)
            image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
            text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

        fused_features = torch.cat((image_embeds, text_embeds), dim=1)
        return self.classifier(fused_features)
