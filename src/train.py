"""Entry-point for training a ResNet classifier on BritishMuseum artifacts."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .data import DatasetArtifacts, prepare_dataloaders
from .model import build_resnet_classifier


@dataclass
class TrainMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    return correct / labels.size(0)


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion,
    optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    total = 0

    for images, labels in tqdm(dataloader, desc="train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        running_acc += _accuracy(logits, labels) * batch_size
        total += batch_size

    return {
        "loss": running_loss / total,
        "acc": running_acc / total,
    }


def evaluate(model: nn.Module, dataloader, criterion, device: torch.device) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="val", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_acc += _accuracy(logits, labels) * batch_size
            total += batch_size

    return {
        "loss": running_loss / total,
        "acc": running_acc / total,
    }


def save_checkpoint(state: Dict, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, checkpoint_path)


def run_training(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    _set_seed(args.seed)

    print(f"Using device: {device}")
    top_k = args.top_k_labels if args.top_k_labels and args.top_k_labels > 0 else None

    artifacts: DatasetArtifacts = prepare_dataloaders(
        dataset_name=args.dataset_name,
        image_size=args.image_size,
        batch_size=args.batch_size,
        val_split=args.val_split,
        seed=args.seed,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        label_column=args.label_column,
        top_k_labels=top_k,
    )

    num_classes = len(artifacts.label_names)
    model = build_resnet_classifier(
        num_classes=num_classes,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    metrics_path = output_dir / "metrics.json"
    checkpoint_path = output_dir / "checkpoints" / "best.pt"

    history: Dict[str, list] = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_stats = train_one_epoch(model, artifacts.train_loader, criterion, optimizer, device)
        val_stats = evaluate(model, artifacts.val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_stats["loss"])
        history["train_acc"].append(train_stats["acc"])
        history["val_loss"].append(val_stats["loss"])
        history["val_acc"].append(val_stats["acc"])

        print(
            f"train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} "
            f"train_acc={train_stats['acc']:.4f} val_acc={val_stats['acc']:.4f}"
        )

        if val_stats["acc"] > best_val_acc:
            best_val_acc = val_stats["acc"]
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": best_val_acc,
                    "label_names": artifacts.label_names,
                },
                checkpoint_path,
            )

    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump({"history": history, "best_val_acc": best_val_acc}, fp, indent=2)

    print(f"Training complete. Best val acc: {best_val_acc:.4f}")
    print(f"Metrics saved to {metrics_path}")
    print(f"Checkpoint saved to {checkpoint_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ResNet classifier on BritishMuseum artifacts")
    parser.add_argument("--dataset-name", default="ArtifactClfDurham/BritishMuseum-white")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cuda, cpu, or other torch device string")
    parser.add_argument("--pretrained", action="store_true", help="load ImageNet pretrained weights")
    parser.add_argument("--freeze-backbone", action="store_true", help="freeze the convolutional backbone")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional datasets cache directory")
    parser.add_argument("--label-column", type=str, default="Culture", help="Column to treat as the target label")
    parser.add_argument(
        "--top-k-labels",
        type=int,
        default=20,
        help="Keep only the top-K most frequent labels (set to 0 to use every label)",
    )
    parser.add_argument("--max-train-samples", type=int, default=None, help="Limit number of training samples for smoke tests")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Limit number of validation samples for smoke tests")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
