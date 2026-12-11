"""Model definitions, identical to the training notebook. Both take a 1x48x48 tensor in [0, 1]."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def conv_block(cin, cout, p_drop):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout(p_drop))


class ScratchCNN(nn.Module):
    def __init__(self, n_classes=7):
        super().__init__()
        self.features = nn.Sequential(conv_block(1, 64, 0.1), conv_block(64, 128, 0.2),
                                      conv_block(128, 256, 0.3), conv_block(256, 512, 0.4))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(512, n_classes))

    def forward(self, x):
        return self.head(self.features((x - 0.5) / 0.5))


class ResNet18FER(nn.Module):
    def __init__(self, n_classes=7, pretrained=False):
        super().__init__()
        self.net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=96, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        return self.net((x - self.mean) / self.std)


ARCHS = {"scratch_cnn": ScratchCNN, "resnet18": ResNet18FER}
