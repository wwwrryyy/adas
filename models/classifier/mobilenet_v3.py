"""
mobilenet_v3.py
===============
Lightweight MobileNetV3-style CNN classifier for Stage 3 64x64 ROI hazard classification.

Uses depthwise separable inverted residual blocks, Hardswish/ReLU activations,
mean-pooled global features (ONNX-friendly ReduceMean), and temperature-scaled
softmax calibration.
"""

import math

import torch
import torch.nn as nn


def _make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class InvertedResidual(nn.Module):
    """MobileNetV3-style inverted residual block with depthwise separable conv."""

    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_hardswish: bool = True,
    ):
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        act: nn.Module = nn.Hardswish(inplace=True) if use_hardswish else nn.ReLU(inplace=True)
        padding = (kernel_size - 1) // 2

        layers: list[nn.Module] = []
        if hidden_ch != in_ch:
            layers.extend([
                nn.Conv2d(in_ch, hidden_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_ch),
                act,
            ])

        layers.extend([
            nn.Conv2d(
                hidden_ch,
                hidden_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=hidden_ch,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_ch),
            nn.Hardswish(inplace=True) if use_hardswish else nn.ReLU(inplace=True),
            nn.Conv2d(hidden_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return x + out
        return out


class MobileNetV3Classifier(nn.Module):
    """Lightweight CNN hazard classifier for 64x64 RGB ROI crops.

    Args:
        in_channels: Input channel count (3 for RGB ROI).
        num_classes: Number of road hazard classes (>= 2).
        width_mult: Channel width multiplier (> 0).
        temperature: Positive temperature for calibrated softmax probabilities.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 6,
        width_mult: float = 1.0,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if not math.isfinite(width_mult) or width_mult <= 0:
            raise ValueError("width_mult must be finite and positive.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.register_buffer("temperature", torch.tensor(float(temperature), dtype=torch.float32))

        c0 = _make_divisible(16 * width_mult)
        c1 = _make_divisible(16 * width_mult)
        c2 = _make_divisible(24 * width_mult)
        c3 = _make_divisible(40 * width_mult)
        c4 = _make_divisible(48 * width_mult)
        c5 = _make_divisible(96 * width_mult)
        head_ch = _make_divisible(128 * width_mult)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.Hardswish(inplace=True),
        )

        self.features = nn.Sequential(
            InvertedResidual(c0, c1, c1, kernel_size=3, stride=1, use_hardswish=False),
            InvertedResidual(c1, _make_divisible(48 * width_mult), c2, kernel_size=3, stride=2, use_hardswish=False),
            InvertedResidual(c2, _make_divisible(72 * width_mult), c2, kernel_size=3, stride=1, use_hardswish=False),
            InvertedResidual(c2, _make_divisible(96 * width_mult), c3, kernel_size=5, stride=2, use_hardswish=True),
            InvertedResidual(c3, _make_divisible(120 * width_mult), c4, kernel_size=5, stride=1, use_hardswish=True),
            InvertedResidual(c4, _make_divisible(192 * width_mult), c5, kernel_size=5, stride=2, use_hardswish=True),
        )

        self.head = nn.Sequential(
            nn.Linear(c5, head_ch),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(head_ch, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits [B, num_classes] for [B, C, H, W] input."""
        if not torch.jit.is_tracing():
            if x.ndim != 4:
                raise ValueError(f"Expected 4D tensor [B, C, H, W], got shape {tuple(x.shape)}")
            if x.shape[1] != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} input channels, got {x.shape[1]}"
                )
            if x.shape[2] <= 0 or x.shape[3] <= 0:
                raise ValueError(
                    f"Height and width must be positive, got {(x.shape[2], x.shape[3])}"
                )

        feat = self.features(self.stem(x))
        pooled = feat.mean(dim=(2, 3))
        return self.head(pooled)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return temperature-scaled class probabilities summing to 1.0."""
        logits = self.forward(x)
        return torch.softmax(logits / self.temperature, dim=-1)
