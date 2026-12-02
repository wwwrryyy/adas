"""
corruption.py
=============
Synthetic degradation pipeline for RGB and grayscale frames.

Applies deterministic or randomized multiplicative corruption (Rayleigh and Gamma)
and loads RGB/grayscale images normalized to [0, 1] float32.
"""

import math
import os

import cv2
import numpy as np


def apply_rayleigh_speckle(
    image: np.ndarray,
    scale: float = 0.3,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply multiplicative Rayleigh noise to [0, 1] float32 image."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.rayleigh(scale=scale, size=image.shape).astype(np.float32)
    noise = noise / np.float32(scale * np.sqrt(np.pi / 2.0))
    corrupted = image * noise
    return np.clip(corrupted, 0.0, 1.0).astype(np.float32)


def apply_gamma_speckle(
    image: np.ndarray,
    num_looks: float = 3.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply multiplicative Gamma noise to [0, 1] float32 image."""
    if not math.isfinite(num_looks) or num_looks <= 0:
        raise ValueError(f"num_looks must be finite and positive, got {num_looks}")
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.gamma(
        shape=num_looks, scale=1.0 / num_looks, size=image.shape
    ).astype(np.float32)
    corrupted = image * noise
    return np.clip(corrupted, 0.0, 1.0).astype(np.float32)


def corrupt_image(
    image: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply randomized multiplicative corruption using the supplied RNG."""
    if rng is None:
        rng = np.random.default_rng()

    mode = rng.choice(["rayleigh", "gamma", "both"])

    if mode == "rayleigh":
        scale = float(rng.uniform(0.15, 0.5))
        return apply_rayleigh_speckle(image, scale=scale, rng=rng)
    if mode == "gamma":
        num_looks = float(rng.uniform(1.0, 5.0))
        return apply_gamma_speckle(image, num_looks=num_looks, rng=rng)

    scale = float(rng.uniform(0.15, 0.35))
    num_looks = float(rng.uniform(2.0, 5.0))
    result = apply_rayleigh_speckle(image, scale=scale, rng=rng)
    return apply_gamma_speckle(result, num_looks=num_looks, rng=rng)


def load_and_normalize(path: str, grayscale: bool = False) -> np.ndarray:
    """Load an image from disk as RGB (default) or grayscale in [0, 1] float32."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image file not found: {path}")
    flags = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(path, flags)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    if not grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def generate_pair(
    clean: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a (corrupted, clean) training pair from a clean image."""
    corrupted = corrupt_image(clean, rng=rng)
    return corrupted, clean
