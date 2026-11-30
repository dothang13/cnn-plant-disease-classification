"""
train_resnet18.py – Huấn luyện ResNet-18 (from scratch) theo quy ước chung (Tasks T09 -> T13)
Tác giả: Đặng Quang Sơn
Quy chuẩn áp dụng (COMMON EXPERIMENT CONFIG):
  - Seed: 42 (reproducibility)
  - Batch size: 32 | Epochs: 20
  - Loss: CrossEntropyLoss
  - Optimizer: Adam (lr=0.001, weight_decay=1e-4)
  - LR Scheduler: ReduceLROnPlateau (patience=3, factor=0.5)
  - Lưu checkpoint mỗi 5 epochs, lưu best model (val_acc cao nhất) -> resnet18_best.pth
  - Lưu training_history (JSON/CSV) & vẽ biểu đồ kiểm tra Overfitting
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# Đảm bảo import được cả preprocessing.py (trong code/) và resnet18.py (ở root hoặc code/)
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path in (str(CURRENT_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from evaluate_resnet18 import evaluate_model  # noqa: E402
from preprocessing import get_dataloaders, set_seed  # noqa: E402
from resnet18 import count_parameters, get_model  # noqa: E402


def train_one_epoch(model, loader, criterion, optimizer, device, max_batches=None):
    """Chạy 1 epoch huấn luyện: Forward -> Loss -> Backward -> Update weights."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def validate_one_epoch(model, loader, criterion, device, max_batches=None):
    """Chấm điểm trên tập Valid (tắt gradient để tiết kiệm RAM và không học lén)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def save_training_history(history, output_dir):
    """Lưu lịch sử huấn luyện ra JSON và CSV (Task T11)."""
    output_dir = Path(output_dir)
    json_path = output_dir / "resnet18_training_history.json"
    csv_path = output_dir / "resnet18_training_history.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    if history:
        fieldnames = list(history[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)

    return json_path, csv_path


def plot_learning_curves(history, output_dir):
    """Vẽ biểu đồ Train vs Val Loss & Accuracy để phát hiện Overfitting (Task T11)."""
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] * 100 for row in history]
    val_acc = [row["val_acc"] * 100 for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Valid Loss")
    axes[0].set_title("ResNet-18 Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train Accuracy")
    axes[1].plot(epochs, val_acc, marker="s", label="Valid Accuracy")
    axes[1].set_title("ResNet-18 Training vs Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plot_path = Path(output_dir) / "resnet18_learning_curves.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    return plot_path


def run_training(
    data_root,
    label_map_path,
    output_dir,
    epochs=20,
    batch_size=32,
    lr=0.001,
    weight_decay=1e-4,
    seed=42,
    early_stopping_patience=None,
    resume_path=None,
    dry_run=False,
):
    """Pipeline huấn luyện hoàn chỉnh cho ResNet-18."""
    output_dir = Path(output_dir)
    ckpt_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cố định Seed & Chọn Device
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 0 if (os.name == "nt" or dry_run) else 2
    max_batches = 2 if dry_run else None
    if dry_run:
        epochs = 1

    print("=" * 65)
    print("  HUẤN LUYỆN RESNET-18 (FROM SCRATCH) – ĐẶNG QUANG SƠN")
    print("=" * 65)
    print(f"  Device       : {device}" + (" [DRY-RUN MODE: 1 epoch, 2 batches]" if dry_run else ""))
    print(f"  Data Root    : {data_root}")
    print(f"  Output Dir   : {output_dir}")
    print(f"  Config       : Epochs={epochs} | Batch={batch_size} | LR={lr} | Seed={seed}")

    # 2. Nạp DataLoader dùng chung từ preprocessing.py
    loaders = get_dataloaders(
        data_root=data_root,
        label_mapping_path=label_map_path,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    # 3. Khởi tạo Mô hình (from scratch), Loss, Optimizer, LR Scheduler (Task T09)
    model = get_model(num_classes=7).to(device)
    total_params, _ = count_parameters(model)
    print(f"  Parameters   : {total_params:,} ({total_params / 1e6:.2f}M)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5
    )

    start_epoch = 1
    best_val_acc = 0.0
    best_val_loss = float("inf")
    no_improve_count = 0
    history = []
    elapsed_before_resume = 0.0

    # Hỗ trợ chạy tiếp từ checkpoint nếu Colab bị ngắt kết nối giữa chừng
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        history = ckpt.get("history", [])
        elapsed_before_resume = ckpt.get("elapsed_time_sec", 0.0)
        print(f"[+] Đã khôi phục từ checkpoint epoch {ckpt['epoch']} -> chạy tiếp từ epoch {start_epoch}")

    best_tmp_path = output_dir / "best_model_tmp.pth"
    best_final_path = output_dir / "resnet18_best.pth"

    # 4. Vòng lặp huấn luyện chính (Task T10 -> T12)
    train_start_time = time.time()
    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, max_batches=max_batches
        )
        val_loss, val_acc = validate_one_epoch(
            model, loaders["valid"], criterion, device, max_batches=max_batches
        )

        scheduler.step(val_loss)
        ep_time = time.time() - ep_start
        total_elapsed = elapsed_before_resume + (time.time() - train_start_time)

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "epoch_time_sec": round(ep_time, 2),
        }
        history.append(record)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"LR={current_lr:.6f} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc*100:.2f}% | "
            f"Valid Loss={val_loss:.4f} Acc={val_acc*100:.2f}% | "
            f"Time={ep_time:.1f}s"
        )

        # Lưu best model mỗi khi val_acc đạt kỷ lục mới (hoặc epoch đầu tiên trong dry-run)
        if val_acc > best_val_acc or not best_tmp_path.exists():
            best_val_acc = max(val_acc, best_val_acc)
            best_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "training_time_sec": total_elapsed,
            }
            torch.save(best_payload, best_tmp_path)
            torch.save(best_payload, best_final_path)
            print(f"    --> [*] Đã cập nhật best model (val_acc={val_acc*100:.2f}%)")

        # Lưu checkpoint định kỳ mỗi 5 epochs (Task T10)
        if epoch % 5 == 0 or epoch == epochs:
            ckpt_path = ckpt_dir / f"resnet18_ckpt_epoch_{epoch:02d}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "history": history,
                    "elapsed_time_sec": total_elapsed,
                },
                ckpt_path,
            )
            print(f"    --> [+] Đã lưu checkpoint: {ckpt_path.name}")

        # Cập nhật file lịch sử sau mỗi epoch để an toàn nếu Colab bị ngắt
        save_training_history(history, output_dir)

        # Kiểm tra EarlyStopping (nếu được bật)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_count = 0
        else:
            no_improve_count += 1
            if early_stopping_patience and no_improve_count >= early_stopping_patience:
                print(f"[!] EarlyStopping kích hoạt sau {early_stopping_patience} epochs không cải thiện val_loss.")
                break

    total_training_time = elapsed_before_resume + (time.time() - train_start_time)

    # Cập nhật lại training_time_sec tổng vào file best cuối cùng (Task T12)
    best_ckpt = torch.load(best_final_path, map_location=device, weights_only=False)
    best_ckpt["training_time_sec"] = total_training_time
    torch.save(best_ckpt, best_final_path)

    # Vẽ biểu đồ Train vs Valid (Task T11)
    curve_path = plot_learning_curves(history, output_dir)
    print(f"\n[+] Hoàn tất huấn luyện trong {total_training_time:.2f}s ({total_training_time / 60:.2f} phút)")
    print(f"[+] Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"[+] Đã lưu biểu đồ học tập: {curve_path}")

    # 5. Đánh giá trên tập Test (Task T13)
    model.load_state_dict(best_ckpt["model_state_dict"])
    evaluate_model(
        model=model,
        test_loader=loaders["test"],
        device=device,
        label_mapping_path=label_map_path,
        weights_path=str(best_final_path),
        output_dir=output_dir,
        training_time_sec=total_training_time,
        max_batches=max_batches,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá ResNet-18")
    parser.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "datasets"))
    parser.add_argument("--label-map", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "resnet18"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping", type=int, default=None, help="VD: 5 nếu muốn bật EarlyStopping")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn file checkpoint để chạy tiếp")
    parser.add_argument("--dry-run", action="store_true", help="Chạy thử nhanh 1 epoch (2 batch) kiểm tra pipeline")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    label_map = args.label_map or os.path.join(args.data_root, "label_mapping.json")
    run_training(
        data_root=args.data_root,
        label_map_path=label_map,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        early_stopping_patience=args.early_stopping,
        resume_path=args.resume,
        dry_run=args.dry_run,
    )
