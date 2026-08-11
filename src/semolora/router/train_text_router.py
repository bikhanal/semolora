"""Train the prompt-only router (DistilBERT + linear head)."""

from argparse import ArgumentParser

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

from semolora.router.datasets import TextRouterDataset
from semolora.router.models import TEXT_BACKBONE, TextRouter, default_device


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc="Training"):
        optimizer.zero_grad()

        logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        )
        loss = loss_fn(logits, batch["label"].to(device))

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def val_epoch(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating"):
            labels = batch["label"].to(device)
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            total_loss += loss_fn(logits, labels).item()

            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total


def main():
    parser = ArgumentParser(description="Train the text-only router")
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--output", default="text_router_best.pt", help="Where to save the best weights")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    args = parser.parse_args()

    device = default_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(TEXT_BACKBONE)

    train_ds = TextRouterDataset(args.train, tokenizer, max_len=args.max_len)
    val_ds = TextRouterDataset(args.val, tokenizer, max_len=args.max_len)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    model = TextRouter().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_dl, optimizer, loss_fn, device)
        val_loss, val_acc = val_epoch(model, val_dl, loss_fn, device)

        print(f"[Epoch {epoch+1}/{args.epochs}] Train loss: {train_loss:.4f} | "
              f"Val loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), args.output)
            print(f"  --> Saved better model to {args.output}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    print(f"Finished training. Best model saved at: {args.output}")


if __name__ == "__main__":
    main()
