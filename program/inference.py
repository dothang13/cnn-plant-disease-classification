"""Pipeline tiền xử lý ảnh và suy luận phân loại bệnh lá cây."""

import json
import time
from typing import Any, Dict, List

import torch
from PIL import Image
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, LABEL_MAPPING_PATH


INFERENCE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def load_label_mapping() -> Dict[str, Any]:
    """Đọc bảng ánh xạ nhãn từ label_mapping.json."""
    with open(LABEL_MAPPING_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "num_classes": int(data["_meta"]["total_classes"]),
        "idx_to_label": {int(k): v for k, v in data["idx_to_label"].items()},
        "idx_to_display": {int(k): v for k, v in data["idx_to_display"].items()},
    }


def _split_display_label(display_name: str) -> tuple[str, str]:
    """Tách tên hiển thị dạng 'Apple – Black Rot' thành (cây, tình trạng)."""
    for sep in ("–", "-"):
        if sep in display_name:
            parts = [p.strip() for p in display_name.split(sep, maxsplit=1)]
            return parts[0], parts[1]
    return display_name, ""


def predict_image(
    model: torch.nn.Module,
    device: torch.device,
    image: Image.Image,
    label_mapping: Dict[str, Any],
) -> Dict[str, Any]:
    """Chạy suy luận 1 ảnh PIL và trả về kết quả top-1 cùng phân bố 7 lớp."""
    rgb_image = image.convert("RGB")
    tensor = INFERENCE_TRANSFORM(rgb_image).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    idx_to_display = label_mapping["idx_to_display"]
    idx_to_label = label_mapping["idx_to_label"]

    ranked: List[Dict[str, Any]] = []
    for idx, prob in enumerate(probs):
        display_name = idx_to_display[idx]
        plant, condition = _split_display_label(display_name)
        ranked.append(
            {
                "index": idx,
                "label": idx_to_label[idx],
                "display_name": display_name,
                "plant": plant,
                "condition": condition,
                "is_healthy": condition.lower() == "healthy",
                "probability": float(prob),
                "confidence_pct": float(prob) * 100.0,
            }
        )

    ranked.sort(key=lambda item: item["probability"], reverse=True)
    top_result = ranked[0]

    return {
        "top_prediction": top_result,
        "all_predictions": ranked,
        "inference_ms": elapsed_ms,
        "device": str(device).upper(),
    }
