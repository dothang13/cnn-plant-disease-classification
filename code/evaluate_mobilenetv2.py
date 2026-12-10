"""Đánh giá MobileNetV2 trên tập Test và xuất các chỉ số của nhóm."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from mobilenetv2 import MobileNetV2
from preprocessing import PlantDiseaseDataset, val_test_transform
from train_mobilenetv2 import HISTORY_NAME, OUTPUT_DIR, PROJECT_ROOT, WEIGHTS_NAME


def predict(model, loader, device):
    model.eval()
    labels = []
    predictions = []
    inference_time = 0.0
    on_cuda = device.type == "cuda"

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            if on_cuda:
                if not labels:
                    model(images)
                torch.cuda.synchronize()
            started_at = time.perf_counter()
            logits = model(images)
            if on_cuda:
                torch.cuda.synchronize()
            inference_time += time.perf_counter() - started_at
            labels.extend(targets.tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    if not labels:
        raise ValueError("Tập Test không có ảnh.")
    return labels, predictions, inference_time


def evaluate(args):
    label_map = args.label_map or args.data_root / "label_mapping.json"
    dataset = PlantDiseaseDataset(
        root=args.data_root,
        split="test",
        label_mapping_path=label_map,
        transform=val_test_transform,
        list_file=args.data_root / "test_list.txt",
    )
    with label_map.open(encoding="utf-8") as file:
        mapping = json.load(file)
    class_ids = list(range(dataset.num_classes))
    display_names = mapping.get("idx_to_display") or mapping["idx_to_label"]
    class_names = [display_names[str(idx)] for idx in class_ids]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    weights = args.weights or args.output_dir / WEIGHTS_NAME
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = MobileNetV2(num_classes=dataset.num_classes)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.to(device)

    history_path = args.history
    if history_path is None and args.weights is None:
        candidate = weights.with_name(HISTORY_NAME)
        if candidate.is_file():
            history_path = candidate
    training_time = checkpoint.get("training_time_sec")
    if history_path is not None:
        with history_path.open(encoding="utf-8") as file:
            training_time = json.load(file).get("training_time_sec")

    labels, predictions, inference_time = predict(model, loader, device)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, average="macro", zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    total_params = sum(param.numel() for param in model.parameters())
    summary = {
        "model": "MobileNetV2",
        "num_test_images": len(labels),
        "accuracy": round(accuracy_score(labels, predictions), 6),
        "precision_macro": round(float(precision), 6),
        "recall_macro": round(float(recall), 6),
        "f1_macro": round(float(f1), 6),
        "training_time_sec": round(training_time, 2) if training_time is not None else None,
        "training_time_min": round(training_time / 60, 2) if training_time is not None else None,
        "inference_time_ms_per_image": round(inference_time / len(labels) * 1000, 4),
        "model_size_mb": round(weights.stat().st_size / 1024**2, 3),
        "parameters_total": total_params,
        "parameters_m": round(total_params / 1e6, 3),
    }
    results = {
        **summary,
        "class_names": class_names,
        "classification_report": classification_report(
            labels,
            predictions,
            labels=class_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": matrix.tolist(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "mobilenetv2_evaluation_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "mobilenetv2_evaluation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    figure, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=axis,
    )
    axis.set(title="MobileNetV2 – Confusion Matrix (Test Set)",
             xlabel="Predicted Label", ylabel="True Label")
    axis.tick_params(axis="x", labelrotation=30)
    axis.tick_params(axis="y", labelrotation=0)
    figure.tight_layout()
    figure.savefig(args.output_dir / "mobilenetv2_confusion_matrix.png", dpi=150)
    plt.close(figure)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--label-map", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--weights", type=Path, help=f"Mặc định đọc {WEIGHTS_NAME} trong output-dir.")
    parser.add_argument("--history", type=Path, help="File lịch sử JSON cho trọng số chỉ định.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
