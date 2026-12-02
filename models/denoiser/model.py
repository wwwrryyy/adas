"""
model.py
========
Lightweight single-pass (T=1) RGB U-Net for ADAS adverse weather denoising.

Architecture: Encoder-decoder with skip connections using Conv2d + BatchNorm2d + SiLU
blocks and nearest-neighbor upsampling for deterministic TensorRT / QNN / TIDL export.
Supports single RGB frames (in_channels=3) or stacked temporal frames (e.g., in_channels=9).
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm2d -> SiLU block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpConvBlock(nn.Module):
    """Nearest-neighbor 2x upsample followed by Conv2d -> BatchNorm2d -> SiLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightweightUNet(nn.Module):
    """Single-pass lightweight CNN U-Net for real-time weather restoration.

    Args:
        in_channels: Input channel count (3 for single RGB frame, 9 for 3-frame RGB stack).
        out_channels: Output channel count (3 for RGB restored frame).
        base_ch: Base channel width (doubled at each encoder stage).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_ch: int = 32,
    ):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or base_ch <= 0:
            raise ValueError("in_channels, out_channels, and base_ch must be positive.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_ch = base_ch

        # --- Encoder ---
        self.enc1 = ConvBlock(in_channels, base_ch, stride=2)       # [B, base, H/2, W/2]
        self.enc2 = ConvBlock(base_ch, base_ch * 2, stride=2)       # [B, base*2, H/4, W/4]
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, stride=1)   # [B, base*4, H/4, W/4]

        # --- Decoder ---
        self.dec1 = UpConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)  # [B, base*2, H/2, W/2]
        self.dec2 = UpConvBlock(base_ch * 2 + base_ch, base_ch)          # [B, base, H, W]

        # --- Continuous [0, 1] pixel readout ---
        self.out_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run single-pass weather restoration on [B, C, H, W] input."""
        if not torch.jit.is_tracing():
            if x.ndim != 4:
                raise ValueError(f"Expected 4D tensor [B, C, H, W], got shape {tuple(x.shape)}")
            if x.shape[1] != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} input channels, got {x.shape[1]}"
                )
            if x.shape[2] <= 0 or x.shape[3] <= 0 or x.shape[2] % 4 != 0 or x.shape[3] % 4 != 0:
                raise ValueError(
                    f"Height and width must be positive multiples of 4, got {(x.shape[2], x.shape[3])}"
                )

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        d1 = self.dec1(torch.cat([e3, e2], dim=1))
        d2 = self.dec2(torch.cat([d1, e1], dim=1))
        return torch.sigmoid(self.out_conv(d2))
