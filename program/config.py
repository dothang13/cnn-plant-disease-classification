"""Cấu hình đường dẫn, bảng màu và danh sách 4 mô hình phân loại."""

from pathlib import Path

PROGRAM_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROGRAM_DIR.parent
CODE_DIR = ROOT_DIR / "code"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODEL_DIR = PROGRAM_DIR / "model"
LABEL_MAPPING_PATH = (
    ROOT_DIR / "datasets" / "label_mapping.json"
    if (ROOT_DIR / "datasets" / "label_mapping.json").exists()
    else ROOT_DIR / "label_mapping.json"
)

# Bảng màu chủ đạo theo yêu cầu giao diện
PRIMARY_COLOR = "#2B7457"
BACKGROUND_COLOR = "#FFFFFF"
SECONDARY_COLOR = "#4C956C"

# Cấu hình tiền xử lý chuẩn (đồng bộ với preprocessing.py)
INPUT_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_REGISTRY = {
    "alexnet": {
        "key": "alexnet",
        "name": "AlexNet",
        "subtitle": "From Scratch · 224×224",
        "weights_path": MODEL_DIR / "alexnet" / "alexnet_best.pth",
        "fallback_weights_paths": [
            OUTPUTS_DIR / "alexnet" / "alexnet_best.pth",
        ],
        "description": "Kiến trúc CNN cổ điển (5 tầng tích chập + 3 tầng kết nối đầy đủ).",
    },
    "resnet18": {
        "key": "resnet18",
        "name": "ResNet-18",
        "subtitle": "Residual Network · 18 tầng",
        "weights_path": MODEL_DIR / "resnet18" / "resnet18_best.pth",
        "fallback_weights_paths": [
            OUTPUTS_DIR / "resnet18" / "resnet18_best.pth",
        ],
        "description": "Sử dụng kết nối tắt (Skip Connection) giúp trích xuất đặc trưng sâu.",
    },
    "vgg16_bn": {
        "key": "vgg16_bn",
        "name": "VGG16-BN",
        "subtitle": "VGG16 + BatchNorm",
        "weights_path": MODEL_DIR / "vgg16_bn" / "vgg16bn_best.pth",
        "fallback_weights_paths": [
            OUTPUTS_DIR / "vgg16_bn" / "vgg16bn_best.pth",
        ],
        "description": "Mạng sâu với bộ lọc 3×3 kết hợp Batch Normalization.",
    },
    "mobilenetv2": {
        "key": "mobilenetv2",
        "name": "MobileNetV2",
        "subtitle": "Lightweight · Inverted Residual",
        "weights_path": MODEL_DIR / "mobilenet" / "mobilenetv2_best.pth",
        "fallback_weights_paths": [
            OUTPUTS_DIR / "mobilenetv2" / "mobilenetv2_best.pth",
        ],
        "description": "Mô hình gọn nhẹ tối ưu tốc độ với Depthwise Separable Conv.",
    },
}

MODEL_ORDER = ["alexnet", "resnet18", "vgg16_bn", "mobilenetv2"]


def resolve_weights_path(model_key: str) -> Path:
    """Tìm file trọng số ưu tiên trong program/model/, fallback sang outputs/."""
    meta = MODEL_REGISTRY[model_key]
    candidates = [meta["weights_path"], *meta.get("fallback_weights_paths", [])]
    for path in candidates:
        if path.exists():
            return path
    return meta["weights_path"]
