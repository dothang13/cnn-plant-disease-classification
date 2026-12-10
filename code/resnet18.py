"""
Architecture: ResNet-18 (from scratch)
Author: Đặng Quang Sơn
Task: T07 - Xây dựng kiến trúc ResNet18 từ đầu (không sử dụng pretrained weights)
Dataset: PlantVillage 7 classes
Input Size: (3, 224, 224)
Output: (num_classes=7)
"""

import torch
import torch.nn as nn
import time


class BasicBlock(nn.Module):
    """
    Khối Residual cơ bản (BasicBlock) dùng cho ResNet-18 và ResNet-34.
    Bao gồm 2 lớp tích chập 3x3 với Batch Normalization và Skip Connection (đường tắt).
    Công thức: y = F(x) + x
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        
        # Lớp Conv thứ nhất: kích thước kernel 3x3, có thể giảm kích thước không gian nếu stride > 1
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Lớp Conv thứ hai: kích thước kernel 3x3, stride=1 cố định
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Đường tắt (Skip connection / Shortcut): 
        # Nếu số kênh thay đổi hoặc giảm kích thước không gian (stride != 1), 
        # cần dùng Conv 1x1 để điều chỉnh tensor đầu vào x cho khớp kích thước với F(x).
        self.downsample = downsample

    def forward(self, x):
        identity = x

        # Đi qua nhánh chính F(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Điều chỉnh nhánh tắt nếu cần thiết
        if self.downsample is not None:
            identity = self.downsample(x)

        # Cộng phần dư (Residual connection): F(x) + x
        out += identity
        out = self.relu(out)

        return out


class ResNet18(nn.Module):
    """
    Kiến trúc ResNet-18 hoàn chỉnh:
    - Initial Stem: Conv 7x7 (stride=2), BatchNorm, ReLU, MaxPool 3x3 (stride=2)
    - 4 Stages với số lượng blocks: [2, 2, 2, 2]
    - Stage 1: 64 channels, stride 1 (không giảm kích thước)
    - Stage 2: 128 channels, stride 2 (giảm 1/2 kích thước)
    - Stage 3: 256 channels, stride 2 (giảm 1/2 kích thước)
    - Stage 4: 512 channels, stride 2 (giảm 1/2 kích thước)
    - AdaptiveAvgPool2d((1, 1))
    - Fully Connected Classifier: 512 -> num_classes (7)
    """
    def __init__(self, num_classes=7):
        super(ResNet18, self).__init__()
        self.in_channels = 64

        # 1. Tầng khởi tạo (Stem Layer): Nhận ảnh đầu vào (3, 224, 224)
        # Ra: (64, 112, 112) -> sau MaxPool: (64, 56, 56)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 2. Bốn tầng Residual Blocks (Layers 1 -> 4)
        self.layer1 = self._make_layer(BasicBlock, out_channels=64,  blocks=2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, out_channels=128, blocks=2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, out_channels=256, blocks=2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, out_channels=512, blocks=2, stride=2)

        # 3. Phân loại (Classifier)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        # 4. Khởi tạo trọng số ngẫu nhiên theo chuẩn Kaiming / He Normal (cho training from scratch)
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        """Tạo một Stage gồm nhiều BasicBlocks liên tiếp."""
        downsample = None
        # Khi kích thước không gian thay đổi (stride != 1) hoặc số kênh thay đổi
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    out_channels * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        # Block đầu tiên của stage (có thể thực hiện downsampling)
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion

        # Các block còn lại trong stage giữ nguyên kích thước
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Khởi tạo trọng số tối ưu cho mô hình train from scratch."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # 4 Stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Classifier
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def count_parameters(model):
    """Đếm tổng số tham số và số tham số có thể huấn luyện."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def get_model(num_classes=7):
    """Hàm tạo mô hình tiện dụng để tích hợp vào training pipeline và Streamlit."""
    return ResNet18(num_classes=num_classes)


if __name__ == '__main__':
    print("=" * 60)
    print("  KIỂM TRA KIẾN TRÚC RESNET-18 (FROM SCRATCH) - TASK T07")
    print("  Người thực hiện: Đặng Quang Sơn")
    print("=" * 60)

    # 1. Khởi tạo mô hình với 7 classes
    num_classes = 7
    model = get_model(num_classes=num_classes)
    model.eval()

    # 2. Đếm số lượng tham số
    total_params, trainable_params = count_parameters(model)
    print(f"\n[+] Số lượng classes đầu ra: {num_classes}")
    print(f"[+] Tổng số tham số (Total Parameters): {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"[+] Số tham số huấn luyện (Trainable Parameters): {trainable_params:,} ({trainable_params / 1e6:.2f}M)")

    # 3. Kiểm tra Forward Pass với batch giả định (batch_size=4, 3 kênh RGB, 224x224)
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)
    print(f"\n[+] Thử nghiệm Forward Pass với dummy input shape: {tuple(dummy_input.shape)}")

    start_time = time.time()
    with torch.no_grad():
        output = model(dummy_input)
    elapsed_time = (time.time() - start_time) * 1000

    print(f"[+] Kích thước Output: {tuple(output.shape)}")
    print(f"[+] Thời gian xử lý batch 4 ảnh trên CPU: {elapsed_time:.2f} ms")

    # 4. Kiểm tra điều kiện bàn giao của Task T07
    expected_shape = (batch_size, num_classes)
    assert output.shape == expected_shape, f"LỖI: Kích thước mong đợi {expected_shape}, nhưng nhận được {output.shape}"
    print(f"\n===> KẾT QUẢ KIỂM THỬ: THÀNH CÔNG! Output đúng chuẩn (batch={batch_size}, classes={num_classes})")
    print("=" * 60)
