"""Train the multimodal router (frozen CLIP + MLP head)."""

import os
from argparse import ArgumentParser

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from tqdm import tqdm

from semolora.router.datasets import MultimodalRouterDataset
from semolora.router.models import (
    CLIP_BACKBONE,
    DEFAULT_CLASS_WEIGHTS,
    CLIPMultimodalRouter,
    default_device,
)


class EarlyStopper:
    """Tracks the best validation loss and how long it has been since it moved."""

    def __init__(self, patience=3, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def improved(self, val_loss):
        """True if this is a new best; otherwise counts towards patience."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True

        self.counter += 1
        return False

    @property
    def should_stop(self):
        return self.counter >= self.patience


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            labels = batch["label"].to(device)
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["pixel_values"].to(device),
            )
            total_loss += criterion(logits, labels).item()

            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    model.train()
    return total_loss / len(loader), correct / total


def main():
    parser = ArgumentParser(description="Train the multimodal CLIP router")
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--output", default="output/multimodal_router/best_clip_router_weights.pt",
                        help="Where to save the best weights")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval_steps", type=int, default=50, help="Evaluate every N batches")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--dropout_rate", type=float, default=0.20,
                        help="Fraction of training prompts replaced with a generic one")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    device = default_device()
    print(f"Using device: {device}")

    processor = CLIPProcessor.from_pretrained(CLIP_BACKBONE, use_fast=True)
    model = CLIPMultimodalRouter().to(device)

    train_dataset = MultimodalRouterDataset(
        args.train, processor, args.image_root, is_train=True, dropout_rate=args.dropout_rate
    )
    val_dataset = MultimodalRouterDataset(args.val, processor, args.image_root, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # Only the head is trained; the CLIP backbone is frozen.
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.lr)
    class_weights = torch.tensor(DEFAULT_CLASS_WEIGHTS, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    early_stopper = EarlyStopper(patience=args.patience)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    global_step = 0
    stop_training = False

    print("Starting Training...")
    for epoch in range(args.epochs):
        if stop_training:
            break

        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for batch in loop:
            optimizer.zero_grad()
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["pixel_values"].to(device),
            )
            loss = criterion(logits, batch["label"].to(device))

            loss.backward()
            optimizer.step()

            global_step += 1
            loop.set_postfix(loss=loss.item())

            # Step-based evaluation and early stopping
            if global_step % args.eval_steps == 0:
                val_loss, val_acc = evaluate(model, val_loader, criterion, device)
                tqdm.write(f"\nStep {global_step} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

                if early_stopper.improved(val_loss):
                    torch.save(model.state_dict(), args.output)
                    tqdm.write(f"   New best model saved to {args.output}")
                elif early_stopper.should_stop:
                    tqdm.write("\nEarly stopping triggered. Validation loss stopped improving.")
                    stop_training = True
                    break

    print("\nTraining complete.")
    print(f"The best weights have been preserved at: {args.output}")


if __name__ == "__main__":
    main()
