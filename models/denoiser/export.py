"""
export.py
=========
PyTorch -> ONNX export for the Lightweight CNN Weather Denoiser.

Exports the single-pass (T=1) LightweightUNet directly to ONNX for TensorRT / QNN /
TIDL / ONNX Runtime execution without temporal unrolling.
"""

import os
import argparse

import onnx
import torch

try:
    from models.denoiser.model import LightweightUNet
except ImportError:
    from model import LightweightUNet


def export_onnx(args: argparse.Namespace) -> None:
    if args.height <= 0 or args.width <= 0 or args.height % 4 != 0 or args.width % 4 != 0:
        raise ValueError(
            f"height and width must be positive multiples of 4, got {(args.height, args.width)}"
        )
    device = torch.device("cpu")  # Export on CPU for portability
    out_channels = args.out_channels if args.out_channels is not None else args.in_channels

    model = LightweightUNet(
        in_channels=args.in_channels,
        out_channels=out_channels,
        base_ch=args.base_ch,
    ).to(device)

    # Load trained weights
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"[+] Loaded checkpoint: {args.checkpoint}")

    model.eval()

    dummy = torch.randn(1, args.in_channels, args.height, args.width, device=device)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print("[*] Exporting single-pass LightweightUNet to ONNX...")
    torch.onnx.export(
        model,
        dummy,
        args.output,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["corrupted_frame"],
        output_names=["clean_frame"],
        dynamic_axes={
            "corrupted_frame": {0: "batch_size"},
            "clean_frame": {0: "batch_size"},
        },
        dynamo=False,
    )

    onnx.checker.check_model(onnx.load(args.output))
    size_kb = os.path.getsize(args.output) / 1024
    print(f"[+] Exported and verified: {args.output} ({size_kb:.1f} KB)")


def parse_args():
    p = argparse.ArgumentParser(description="Export Lightweight CNN Denoiser to ONNX")
    p.add_argument("--checkpoint", type=str, default=None,
                    help="Path to trained .pt checkpoint.")
    p.add_argument("--output", type=str, default="exports/adas_denoiser_cnn.onnx",
                    help="Output ONNX file path.")
    p.add_argument("--in-channels", type=int, default=3)
    p.add_argument("--out-channels", type=int, default=None)
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    return p.parse_args()


if __name__ == "__main__":
    export_onnx(parse_args())
