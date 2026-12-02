"""
autoencoder.py
==============
Lightweight single-pass (T=1) RGB CNN Autoencoder for ADAS scene reconstruction.

Replaces multi-step spiking autoencoders with standard Conv2d + BatchNorm2d + SiLU
blocks and nearest-neighbor upsampling for deterministic ONNX / TensorRT / QNN / TIDL export.
"""

import torch
import torch.nn as nn


class CNNAutoencoder(nn.Module):
    """Single-pass convolutional autoencoder for normal-scene baseline reconstruction.

    Downsamples spatially by 8x into a compressed latent bottleneck so the network
    cannot learn a trivial identity pass-through on unseen road anomalies.

    Args:
        in_channels: Input/output channel count (3 for RGB frames).
        base_ch: Base channel width.
        latent_ch: Compressed bottleneck channel count.
    """

    def __init__(self, in_channels: int = 3, base_ch: int = 16, latent_ch: int = 16) -> None:
        super().__init__()
        if in_channels <= 0 or base_ch <= 0 or latent_ch <= 0:
            raise ValueError("in_channels, base_ch, and latent_ch must be positive.")

        self.in_channels = in_channels
        self.base_ch = base_ch
        self.latent_ch = latent_ch

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.SiLU(inplace=True),
        )

        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_ch * 4, latent_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(latent_ch),
            nn.SiLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(latent_ch, base_ch * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, in_channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct normal-scene baseline in [0, 1] for [B, C, H, W] input."""
        if not torch.jit.is_tracing():
            if x.ndim != 4:
                raise ValueError(f"Expected 4D tensor [B, C, H, W], got shape {tuple(x.shape)}")
            if x.shape[1] != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} input channels, got {x.shape[1]}"
                )
            if x.shape[2] <= 0 or x.shape[3] <= 0 or x.shape[2] % 8 != 0 or x.shape[3] % 8 != 0:
                raise ValueError(
                    f"Height and width must be positive multiples of 8, got {(x.shape[2], x.shape[3])}"
                )

        z = self.bottleneck(self.encoder(x))
        return torch.sigmoid(self.decoder(z))
