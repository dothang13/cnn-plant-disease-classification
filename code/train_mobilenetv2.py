"""Huấn luyện MobileNetV2 từ đầu trên bộ PlantVillage của nhóm."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm.auto import tqdm

from mobilenetv2 import MobileNetV2
from preprocessing import get_dataloaders


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "mobilenetv2"
WEIGHTS_NAME = "mobilenetv2_best.pth"
HISTORY_NAME = "mobilenetv2_training_history.json"


def run_epoch(model, loader, criterion, device, desc, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)

    if count == 0:
        raise ValueError(f"{desc}: tập dữ liệu không có ảnh.")
    return total_loss / count, correct / count


def save_history(history, best_val_acc, training_time_sec, output_dir):
    summary = {
        "epochs": history,
        "best_val_acc": best_val_acc,
        "training_time_sec": training_time_sec,
    }
    (output_dir / HISTORY_NAME).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "mobilenetv2_training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def plot_training_curves(history, output_dir):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, metric, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], label="Train")
        axis.plot(epochs, [row[f"val_{metric}"] for row in history], label="Validation")
        axis.set(xlabel="Epoch", ylabel=title, title=f"MobileNetV2 – {title}")
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "mobilenetv2_training_curves.png", dpi=150)
    plt.close(fig)


def run_training(args):
    label_map = args.label_map or args.data_root / "label_mapping.json"
    loaders = get_dataloaders(
        data_root=args.data_root,
        label_mapping_path=label_map,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    model = MobileNetV2(num_classes=loaders["train"].dataset.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=3, factor=0.5
        )

    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    started_at = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_started_at = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(
            model, loaders["train"], criterion, device, f"Epoch {epoch} [Train]", optimizer
        )
        val_loss, val_acc = run_epoch(
            model, loaders["valid"], criterion, device, f"Epoch {epoch} [Valid]"
        )
        if args.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "epoch_time_sec": time.perf_counter() - epoch_started_at,
        })
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.output_dir / WEIGHTS_NAME)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        early_stop = args.early_stopping > 0 and epochs_without_improvement >= args.early_stopping

        training_time_sec = time.perf_counter() - started_at
        if epoch % 5 == 0 or epoch == args.epochs or early_stop:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "history": history,
                },
                checkpoint_dir / f"mobilenetv2_epoch_{epoch:02d}.pth",
            )
        save_history(history, best_val_acc, training_time_sec, args.output_dir)
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] LR={lr:.6f} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.2%} | "
            f"Valid Loss={val_loss:.4f} Acc={val_acc:.2%}",
            flush=True,
        )
        if early_stop:
            print(f"Early stopping tại epoch {epoch}.", flush=True)
            break

    plot_training_curves(history, args.output_dir)
    print(f"Best Validation Accuracy: {best_val_acc:.2%} | Kết quả: {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--label-map", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", choices=("plateau", "cosine"), default="plateau")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping", type=int, default=5, help="Số epoch chờ, 0 để tắt.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs phải lớn hơn 0.")
    run_training(args)


if __name__ == "__main__":
    main()
