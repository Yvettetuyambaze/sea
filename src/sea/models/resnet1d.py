"""resnet1d_wang as used by Strodthoff et al., IEEE JBHI 2021.

Matches helme/ecg_ptbxl_benchmarking: stem conv k=7, three BasicBlocks with
kernels [5, 3], inplanes=128, no stem pooling, concat-pool classification head.
fastai is not required.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv1d(in_planes: int, out_planes: int, stride: int = 1, kernel_size: int = 3) -> nn.Conv1d:
    """1D convolution with 'same' padding and no bias (BatchNorm follows it)."""
    return nn.Conv1d(
        in_planes,
        out_planes,
        kernel_size=kernel_size,
        stride=stride,
        padding=(kernel_size - 1) // 2,
        bias=False,
    )


class BasicBlock1d(nn.Module):
    """Residual block: conv -> BN -> ReLU -> conv -> BN, plus a skip connection."""
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, kernel_size=(5, 3), downsample=None):
        super().__init__()
        if isinstance(kernel_size, int):
            # A single int k means kernels (k, k // 2 + 1), as in the original code.
            kernel_size = (kernel_size, kernel_size // 2 + 1)
        self.conv1 = conv1d(inplanes, planes, stride=stride, kernel_size=kernel_size[0])
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv1d(planes, planes, kernel_size=kernel_size[1])
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # When the shape changes (stride 2 or new width) the skip path needs a 1x1 conv.
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class AdaptiveConcatPool1d(nn.Module):
    """Concatenate global average pooling and global max pooling over time (doubles channels)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.adaptive_avg_pool1d(x, 1), F.adaptive_max_pool1d(x, 1)], dim=1)


class ClassifierHead(nn.Module):
    """Pool -> flatten -> BatchNorm -> dropout -> linear layer that outputs one logit per label.

    This is the only part retrained by linear probing.
    """
    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.pool = AdaptiveConcatPool1d()
        self.flatten = nn.Flatten()
        self.bn = nn.BatchNorm1d(in_features * 2)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(self.pool(x))
        return self.fc(self.drop(self.bn(x)))


class ResNet1dWang(nn.Module):
    """The 1D ResNet from the PTB-XL benchmark (Strodthoff et al.).

    Input shape: (batch, leads, samples), e.g. (B, 12, 1000) for 10 s at 100 Hz.
    Output: (batch, num_classes) logits. ``features`` returns the backbone
    feature map, ``head`` turns it into logits.
    """
    def __init__(self, num_classes: int, input_channels: int = 12, inplanes: int = 128, dropout: float = 0.5):
        super().__init__()
        self.inplanes = inplanes
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, inplanes, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(inplanes),
            nn.ReLU(inplace=True),
        )
        # Three residual stages; stages 2 and 3 halve the time axis (stride 2).
        self.layer1 = self._make_layer(inplanes, 1, stride=1)
        self.layer2 = self._make_layer(inplanes, 1, stride=2)
        self.layer3 = self._make_layer(inplanes, 1, stride=2)
        self.head = ClassifierHead(self.inplanes, num_classes, dropout=dropout)
        self.num_classes = num_classes

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        """Build one residual stage of ``blocks`` BasicBlocks."""
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )
        layers = [BasicBlock1d(self.inplanes, planes, stride=stride, kernel_size=(5, 3), downsample=downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock1d(self.inplanes, planes, kernel_size=(5, 3)))
        return nn.Sequential(*layers)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone only: stem + three residual stages (everything except the head)."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def freeze_backbone(self) -> None:
        """Stop gradients through the backbone and put it in eval mode (BN statistics fixed)."""
        for module in (self.stem, self.layer1, self.layer2, self.layer3):
            for param in module.parameters():
                param.requires_grad = False
            module.eval()

    def trainable_parameter_count(self) -> int:
        """Number of parameters that will be updated (useful to confirm freezing)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def resnet1d_wang(num_classes: int, **kwargs) -> ResNet1dWang:
    """Factory function with the same name as in the original benchmark code."""
    return ResNet1dWang(num_classes=num_classes, **kwargs)
