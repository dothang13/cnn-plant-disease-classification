"""
evaluate_resnet18.py – Đánh giá mô hình ResNet-18 trên tập Test (Task T13)
Tác giả: Đặng Quang Sơn
Đầu ra:
  - Các chỉ số: Accuracy, Precision/Recall/F1 (macro), Training Time, Inference Time (ms/ảnh),
    Model Size (MB), Số Parameters (M)
  - File kết quả: resnet18_evaluation.json & resnet18_evaluation.csv
  - Ma trận nhầm lẫn 7x7: resnet18_confusion_matrix.png
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Đảm bảo import được cả preprocessing.py (trong code/) và resnet18.py (ở root hoặc code/)
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path in (str(CURRENT_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from preprocessing import get_dataloaders, set_seed  # noqa: E402
from resnet18 import count_parameters, get_model  # noqa: E402


def load_class_names(label_mapping_path):
    """Đọc tên hiển thị của 7 lớp theo đúng thứ tự index 0..6."""
    with open(label_mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    display_map = mapping.get("idx_to_display") or mapping.get("idx_to_label")
    num_classes = len(mapping["label_to_idx"])
    return [display_map[str(i)] for i in range(num_classes)]


def evaluate_model(
    model,
    test_loader,
    device,
    label_mapping_path,
    weights_path,
    output_dir,
    training_time_sec=None,
    max_batches=None,
):
    """
    Đánh giá đầy đủ mô hình trên tập Test và xuất báo cáo + Confusion Matrix.
    Tham số max_batches dùng cho chế độ --dry-run để test nhanh pipeline.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names(label_mapping_path)
    num_classes = len(class_names)

    model.eval()
    all_preds = []
    all_labels = []

    # Warm-up nhẹ khi chạy GPU để phép đo Inference Time không bị lệch do khởi tạo CUDA
    if device.type == "cuda":
        dummy = torch.randn(1, 3, 224, 224, device=device)
        with torch.no_grad():
            _ = model(dummy)
        torch.cuda.synchronize()

    total_infer_time = 0.0
    total_images = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            outputs = model(images)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            total_infer_time += (t1 - t0)
            total_images += images.size(0)

            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    # 1. Các chỉ số phân loại (Macro Average theo quy ước chung)
    acc = accuracy_score(all_labels, all_preds)
    prec_macro = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    rec_macro = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # 2. Chỉ số hiệu năng & kích thước mô hình
    infer_ms_per_img = (total_infer_time * 1000.0) / max(total_images, 1)
    total_params, _ = count_parameters(model)
    params_millions = total_params / 1e6
    model_size_mb = (
        os.path.getsize(weights_path) / (1024 ** 2)
        if weights_path and os.path.exists(weights_path)
        else 0.0
    )

    # 3. Ma trận nhầm lẫn 7x7 & Classification Report từng lớp
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    cm_path = output_dir / "resnet18_confusion_matrix.png"

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("ResNet-18 (From Scratch) - Confusion Matrix (Test Set)", fontsize=13, pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)
    plt.close()

    per_class_report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "architecture": "ResNet18 (from scratch)",
        "num_test_images": total_images,
        "accuracy": round(float(acc), 6),
        "precision_macro": round(float(prec_macro), 6),
        "recall_macro": round(float(rec_macro), 6),
        "f1_macro": round(float(f1_macro), 6),
        "training_time_sec": round(float(training_time_sec), 2) if training_time_sec is not None else None,
        "training_time_min": round(float(training_time_sec) / 60.0, 2) if training_time_sec is not None else None,
        "inference_time_ms_per_image": round(float(infer_ms_per_img), 4),
        "model_size_mb": round(float(model_size_mb), 4),
        "parameters_total": int(total_params),
        "parameters_millions": round(float(params_millions), 4),
        "confusion_matrix_path": str(cm_path),
        "per_class_report": per_class_report,
    }

    # Lưu JSON đầy đủ
    json_path = output_dir / "resnet18_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Lưu CSV phẳng để Trưởng nhóm (Nhân) dễ tổng hợp vào comparison_table.xlsx (T14)
    csv_path = output_dir / "resnet18_evaluation.csv"
    csv_fields = [
        "architecture",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "training_time_sec",
        "training_time_min",
        "inference_time_ms_per_image",
        "model_size_mb",
        "parameters_millions",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerow({k: metrics[k] for k in csv_fields})

    # In tóm tắt ra màn hình
    print("\n" + "=" * 60)
    print("  KẾT QUẢ ĐÁNH GIÁ RESNET-18 TRÊN TẬP TEST (TASK T13)")
    print("=" * 60)
    print(f"  Số ảnh đánh giá  : {total_images}")
    print(f"  Accuracy         : {acc * 100:.2f}%")
    print(f"  Precision (Macro): {prec_macro * 100:.2f}%")
    print(f"  Recall (Macro)   : {rec_macro * 100:.2f}%")
    print(f"  F1-Score (Macro) : {f1_macro * 100:.2f}%")
    if training_time_sec is not None:
        print(f"  Training Time    : {training_time_sec:.2f}s ({training_time_sec / 60:.2f} phút)")
    print(f"  Inference Time   : {infer_ms_per_img:.4f} ms/ảnh")
    print(f"  Model Size       : {model_size_mb:.2f} MB")
    print(f"  Parameters       : {params_millions:.2f}M ({total_params:,})")
    print(f"\n[+] Đã lưu kết quả tại:")
    print(f"    - {json_path}")
    print(f"    - {csv_path}")
    print(f"    - {cm_path}")
    print("=" * 60)

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá ResNet-18 trên tập Test")
    parser.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "datasets"))
    parser.add_argument("--label-map", type=str, default=None)
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "outputs" / "resnet18" / "resnet18_best.pth"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "resnet18"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    label_map = args.label_map or os.path.join(args.data_root, "label_mapping.json")
    num_workers = 0 if os.name == "nt" else 2

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Thiết bị đánh giá: {device}")

    loaders = get_dataloaders(
        data_root=args.data_root,
        label_mapping_path=label_map,
        batch_size=args.batch_size,
        num_workers=num_workers,
        seed=args.seed,
    )

    model = get_model(num_classes=7).to(device)
    checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)

    train_time = checkpoint.get("training_time_sec") if isinstance(checkpoint, dict) else None
    evaluate_model(
        model=model,
        test_loader=loaders["test"],
        device=device,
        label_mapping_path=label_map,
        weights_path=args.weights,
        output_dir=args.output_dir,
        training_time_sec=train_time,
    )
