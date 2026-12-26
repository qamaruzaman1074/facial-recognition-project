import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class EmbeddingNetwork(nn.Module):
    """ResNet-18 trained from scratch, adapted for 112x112 aligned faces."""

    ARCHITECTURE = "resnet18_arcface_scratch_v1"

    def __init__(self, embedding_dim=128, architecture=ARCHITECTURE):
        super().__init__()
        if architecture != self.ARCHITECTURE:
            raise ValueError(f"Unsupported embedding architecture: {architecture}")
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.backbone = backbone

    def forward(self, images):
        # Inputs are in [0, 1]; scale to [-1, 1] here so every caller matches.
        return F.normalize(self.backbone(images * 2 - 1), p=2, dim=1)
