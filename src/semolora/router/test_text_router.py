"""Evaluate a trained text-only router on a held-out split."""

from argparse import ArgumentParser

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score

from semolora.router.datasets import TextRouterDataset
from semolora.router.models import EXPERT_LABELS, TEXT_BACKBONE, TextRouter, default_device


def main():
    parser = ArgumentParser(description="Test the text-only router")
    parser.add_argument("--test", required=True, help="Path to the test JSONL file")
    parser.add_argument("--weights", default="text_router_best.pt", help="Path to saved model weights")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    args = parser.parse_args()

    device = default_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(TEXT_BACKBONE)

    print(f"Loading test dataset from {args.test}...")
    test_ds = TextRouterDataset(args.test, tokenizer, max_len=args.max_len)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size)

    print(f"Loading model weights from {args.weights}...")
    model = TextRouter().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_dl, desc="Testing"):
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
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
