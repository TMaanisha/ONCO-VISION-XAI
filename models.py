"""
Neural Network Architectures for Medical Image Classification
Supports Transfer Learning (ResNet18, ResNet50, MobileNetV3) and Custom Medical CNN.
"""

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """Convolution + BatchNorm + LeakyReLU + MaxPool block."""
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MedicalCNN(nn.Module):
    """
    Custom 4-stage Convolutional Neural Network designed for medical image classification.
    Lightweight, fast to train on CPU/GPU, and has no external weight dependencies.
    """
    def __init__(self, num_classes: int = 2, in_channels: int = 3, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32, pool=True),    # 224 -> 112
            ConvBlock(32, 64, pool=True),             # 112 -> 56
            ConvBlock(64, 128, pool=True),            # 56 -> 28
            ConvBlock(128, 256, pool=True),           # 28 -> 14
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def build_model(
    model_name: str = "resnet18",
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """
    Factory to construct classification models:
    - 'resnet18': Pretrained ResNet-18 with modified FC head
    - 'resnet50': Pretrained ResNet-50 with modified FC head
    - 'mobilenet_v3': Pretrained MobileNetV3-Small
    - 'custom_cnn': Lightweight custom CNN built from scratch
    """
    name = model_name.lower()

    if name == "custom_cnn":
        return MedicalCNN(num_classes=num_classes, in_channels=3, dropout=dropout)

    elif name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        return model

    elif name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        return model

    elif name in ["mobilenet", "mobilenet_v3"]:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[0].out_features
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model

    else:
        raise ValueError(f"Unsupported model architecture: '{model_name}'. Choose from ['resnet18', 'resnet50', 'mobilenet_v3', 'custom_cnn']")


if __name__ == "__main__":
    dummy = torch.randn(2, 3, 224, 224)
    for m in ["resnet18", "custom_cnn"]:
        net = build_model(m, num_classes=3, pretrained=False)
        out = net(dummy)
        print(f"Model '{m}' output shape: {out.shape}")
