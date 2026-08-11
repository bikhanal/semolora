"""Evaluate a trained multimodal router on a held-out split."""

from argparse import ArgumentParser

import torch
from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score

from semolora.router.datasets import MultimodalRouterDataset
from semolora.router.models import CLIP_BACKBONE, EXPERT_LABELS, CLIPMultimodalRouter, default_device


def main():
    parser = ArgumentParser(description="Test the multimodal CLIP router")
    parser.add_argument("--test", required=True, help="Path to the test JSONL file")
    parser.add_argument("--image_root", required=True, help="Path to image directory")
    parser.add_argument("--weights", default="output/multimodal_router/best_clip_router_weights.pt",
                        help="Path to saved model weights")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    device = default_device()
    print(f"Using device: {device}")

    print("Loading processor...")
    processor = CLIPProcessor.from_pretrained(CLIP_BACKBONE, use_fast=True)

    print(f"Loading test dataset from {args.test}...")
    test_dataset = MultimodalRouterDataset(args.test, processor, args.image_root)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    print(f"Loading model architecture and weights from {args.weights}...")
    model = CLIPMultimodalRouter().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["pixel_values"].to(device),
            )
            all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            all_labels.extend(batch["label"].tolist())

    acc = accuracy_score(all_labels, all_preds)
    print("\n=========================================")
    print(f"Test Accuracy: {acc:.4f}")
    print("=========================================\n")
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=EXPERT_LABELS,
                                labels=range(len(EXPERT_LABELS)), zero_division=0))


if __name__ == "__main__":
    main()
