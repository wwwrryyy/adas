"""
train_cnn_autoencoder.py
========================
Synthetic normal-scene batch generation, unsupervised training of the
lightweight RGB CNN Autoencoder, and ONNX export for automotive deployment.
"""

import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from models.detector.autoencoder import CNNAutoencoder
except ImportError:
    from autoencoder import CNNAutoencoder


def generate_synthetic_road_batch(
    batch_size: int = 16,
    height: int = 128,
    width: int = 128,
    in_channels: int = 3,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Generate synthetic normal-scene RGB/grayscale baselines in [0, 1] float32."""
    if batch_size <= 0 or height <= 0 or width <= 0 or in_channels <= 0:
        raise ValueError("batch_size, height, width, and in_channels must be positive.")
    if rng is None:
        rng = np.random.default_rng()

    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    batch = []
    for _ in range(batch_size):
        freq = float(rng.uniform(2.0, 8.0))
        base = 0.5 + 0.3 * np.sin(freq * xx) * np.cos(freq * yy)
        if in_channels == 1:
            texture = rng.normal(0.0, 0.05, (height, width)).astype(np.float32)
            frame = np.clip(base + texture, 0.0, 1.0).astype(np.float32)[np.newaxis]
        else:
            channels = []
            for _ in range(in_channels):
                texture = rng.normal(0.0, 0.05, (height, width)).astype(np.float32)
                channels.append(np.clip(base + texture, 0.0, 1.0).astype(np.float32))
            frame = np.stack(channels, axis=0)
        batch.append(frame)

    return torch.from_numpy(np.stack(batch, axis=0))


def train_and_export_cnn(output_path: str | None = None) -> str:
    """Train CNNAutoencoder on synthetic normal scenes and export verified ONNX."""
    print("[+] Starting Lightweight CNN Autoencoder Training Pipeline...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training Device: {device}")

    in_channels = 3
    h, w = 128, 128
    epochs = 15
    batch_size = 16

    model = CNNAutoencoder(in_channels=in_channels, base_ch=16).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        num_batches = 10
        for _ in range(num_batches):
            inputs = generate_synthetic_road_batch(
                batch_size=batch_size, height=h, width=w, in_channels=in_channels
            ).to(device)
            noise = torch.randn_like(inputs) * 0.05
            noisy_inputs = torch.clamp(inputs + noise, 0.0, 1.0)

            optimizer.zero_grad()
            reconstructed = model(noisy_inputs)
            loss = criterion(reconstructed, inputs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / num_batches
        if epoch % 3 == 0 or epoch == epochs:
            print(f"    Epoch [{epoch}/{epochs}] - Loss (MSE): {avg_loss:.6f}")

    model_cpu = model.to("cpu").eval()
    if output_path is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(output_dir, "cnn_autoencoder.onnx")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    dummy_input = torch.randn(1, in_channels, h, w, device="cpu")
    torch.onnx.export(
        model_cpu,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input_frame"],
        output_names=["reconstructed_baseline"],
        dynamic_axes={
            "input_frame": {0: "batch_size"},
            "reconstructed_baseline": {0: "batch_size"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(output_path))
    with torch.no_grad():
        y_pt = model_cpu(dummy_input).numpy()
    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    y_ort = session.run(["reconstructed_baseline"], {"input_frame": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(y_pt - y_ort)))
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity check failed: max_diff={max_diff:.6e}")
    print(f"[+] Exported and verified ONNX: {output_path} ({os.path.getsize(output_path) / 1024:.2f} KB)")
    return output_path


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    train_and_export_cnn()
