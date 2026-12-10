"""Định nghĩa kiến trúc và nạp trọng số cho 4 mô hình PlantVillage."""

import sys
from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models

from config import CODE_DIR, MODEL_REGISTRY, resolve_weights_path

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from alexnet import AlexNet  # noqa: E402


class ConvBNReLU(nn.Sequential):
    """Khối Conv2d + BatchNorm2d + ReLU6 cho MobileNetV2."""

    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """Khối Inverted Residual dùng tên tầng `layers` khớp với checkpoint."""

    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int):
        super().__init__()
        self.use_res_connect = stride == 1 and inp == oup
        hidden_dim = int(round(inp * expand_ratio))

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
        layers.extend(
            [
                ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
                nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.layers(x)
        return self.layers(x)


class MobileNetV2(nn.Module):
    """Kiến trúc MobileNetV2 khớp hoàn toàn với mobilenetv2_best.pth."""

    def __init__(self, num_classes: int = 7, dropout: float = 0.2):
        super().__init__()
        input_channel = 32
        last_channel = 1280
        inverted_residual_setting = [
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]

        features = [ConvBNReLU(3, input_channel, stride=2)]
        for t, c, n, s in inverted_residual_setting:
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, c, stride, expand_ratio=t))
                input_channel = c
        features.append(ConvBNReLU(input_channel, last_channel, kernel_size=1))

        self.features = nn.Sequential(*features)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(last_channel, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_device() -> torch.device:
    """Trả về thiết bị suy luận khả dụng (CUDA nếu có, ngược lại CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_architecture(model_key: str, num_classes: int = 7) -> nn.Module:
    """Khởi tạo khung kiến trúc tương ứng với `model_key`."""
    if model_key == "alexnet":
        return AlexNet(num_classes=num_classes)
    if model_key == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_key == "vgg16_bn":
        model = models.vgg16_bn(weights=None)
        for module in model.features.modules():
            if isinstance(module, nn.Conv2d):
                module.bias = None
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        return model
    if model_key == "mobilenetv2":
        return MobileNetV2(num_classes=num_classes)
    raise ValueError(f"Không hỗ trợ mô hình: {model_key}")


def _extract_state_dict(checkpoint: object) -> dict:
    """Trích xuất state_dict từ checkpoint thô hoặc dict có `model_state_dict`."""
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError(f"Định dạng checkpoint không hợp lệ: {type(checkpoint)}")


def load_trained_model(
    model_key: str, num_classes: int = 7, device: torch.device | None = None
) -> Tuple[nn.Module, torch.device]:
    """Khởi tạo và nạp trọng số đã huấn luyện ở chế độ eval()."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Không tìm thấy cấu hình cho mô hình '{model_key}'.")

    target_device = device or get_device()
    weights_path = resolve_weights_path(model_key)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số cho {MODEL_REGISTRY[model_key]['name']}: {weights_path}"
        )

    model = build_architecture(model_key, num_classes=num_classes)
    checkpoint = torch.load(weights_path, map_location=target_device, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(target_device)
    model.eval()
    return model, target_device
