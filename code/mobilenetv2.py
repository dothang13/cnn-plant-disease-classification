"""MobileNetV2 for the team's seven-class PlantVillage dataset."""

import torch
from torch import Tensor, nn


def _conv_bn_relu6(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    groups: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=groups,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    """Expand, apply depthwise convolution, then project linearly."""

    def __init__(
        self, in_channels: int, out_channels: int, stride: int, expansion: int
    ) -> None:
        super().__init__()
        hidden_channels = in_channels * expansion
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expansion != 1:
            layers.append(_conv_bn_relu6(in_channels, hidden_channels, kernel_size=1))

        layers.extend(
            [
                _conv_bn_relu6(
                    hidden_channels,
                    hidden_channels,
                    kernel_size=3,
                    stride=stride,
                    groups=hidden_channels,
                ),
                nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.layers = nn.Sequential(*layers)

    def forward(self, images: Tensor) -> Tensor:
        features = self.layers(images)
        if self.use_residual:
            return images + features
        return features


class MobileNetV2(nn.Module):
    """Accept preprocessed RGB batches and return one logit per class."""

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()

        # MobileNetV2 Table 2: expansion, output channels, repeats, first stride.
        stages = (
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        )

        channels = 32
        features: list[nn.Module] = [_conv_bn_relu6(3, channels, kernel_size=3, stride=2)]
        for expansion, out_channels, repeats, first_stride in stages:
            for block_index in range(repeats):
                stride = first_stride if block_index == 0 else 1
                features.append(InvertedResidual(channels, out_channels, stride, expansion))
                channels = out_channels

        features.append(_conv_bn_relu6(channels, 1280, kernel_size=1))
        self.features = nn.Sequential(*features)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(1280, num_classes))

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, images: Tensor) -> Tensor:
        features = self.features(images)
        return self.classifier(self.pool(features).flatten(1))


if __name__ == "__main__":
    torch.manual_seed(42)
    model = MobileNetV2().eval()
    inputs = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        logits = model(inputs)

    expected_shape = (inputs.size(0), 7)
    if logits.shape != expected_shape or not torch.isfinite(logits).all():
        raise RuntimeError(f"Expected finite logits of shape {expected_shape}, got {logits.shape}")

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Forward pass: {tuple(inputs.shape)} -> {tuple(logits.shape)}")
    print(f"Total parameters: {total_parameters:,} ({total_parameters / 1_000_000:.3f} M)")
