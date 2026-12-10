"""Cấu hình đường dẫn, bảng màu và danh sách 4 mô hình phân loại."""

from pathlib import Path

PROGRAM_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROGRAM_DIR.parent
MODEL_DIR = PROGRAM_DIR / "model"
LABEL_MAPPING_PATH = ROOT_DIR / "label_mapping.json"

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
        "description": "Kiến trúc CNN cổ điển (5 tầng tích chập + 3 tầng kết nối đầy đủ).",
    },
    "resnet18": {
        "key": "resnet18",
        "name": "ResNet-18",
        "subtitle": "Residual Network · 18 tầng",
        "weights_path": MODEL_DIR / "resnet18" / "resnet18_best.pth",
        "description": "Sử dụng kết nối tắt (Skip Connection) giúp trích xuất đặc trưng sâu.",
    },
    "vgg16_bn": {
        "key": "vgg16_bn",
        "name": "VGG16-BN",
        "subtitle": "VGG16 + BatchNorm",
        "weights_path": MODEL_DIR / "vgg16_bn" / "vgg16bn_best.pth",
        "description": "Mạng sâu với bộ lọc 3×3 kết hợp Batch Normalization.",
    },
    "mobilenetv2": {
        "key": "mobilenetv2",
        "name": "MobileNetV2",
        "subtitle": "Lightweight · Inverted Residual",
        "weights_path": MODEL_DIR / "mobilenet" / "mobilenetv2_best.pth",
        "description": "Mô hình gọn nhẹ tối ưu tốc độ với Depthwise Separable Conv.",
    },
}

MODEL_ORDER = ["alexnet", "resnet18", "vgg16_bn", "mobilenetv2"]
