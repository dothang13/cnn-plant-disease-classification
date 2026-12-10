"""
alexnet.py – Kiến trúc AlexNet tự xây dựng từ đầu (Training from Scratch)
Dự án: Nghiên cứu và so sánh hiệu quả các kiến trúc CNN phân loại bệnh trên lá cây
Tác giả: Võ Thành Nhân (Trưởng nhóm)
"""

import torch
import torch.nn as nn


class AlexNet(nn.Module):
    """
    Kiến trúc AlexNet (from scratch) cho ảnh đầu vào 224x224x3.
    Không sử dụng pretrained weights hay torchvision.models.
    """

    def __init__(self, num_classes: int = 7, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: (B, 3, 224, 224) -> (B, 64, 55, 55) -> Pool -> (B, 64, 27, 27)
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Block 2: (B, 64, 27, 27) -> (B, 192, 27, 27) -> Pool -> (B, 192, 13, 13)
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Block 3: (B, 192, 13, 13) -> (B, 384, 13, 13)
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Block 4: (B, 384, 13, 13) -> (B, 256, 13, 13)
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Block 5: (B, 256, 13, 13) -> (B, 256, 13, 13) -> Pool -> (B, 256, 6, 6)
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        """Khởi tạo trọng số ngẫu nhiên (Kaiming cho Conv+ReLU, Normal cho Linear)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


if __name__ == "__main__":
    model = AlexNet(num_classes=7)
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Input shape : {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Total params: {total_params:,} ({total_params / 1e6:.2f} M)")
