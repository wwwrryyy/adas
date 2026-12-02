"""Unit and ONNX-parity tests for the single-pass lightweight CNN ADAS stack."""

import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _assert_onnx_parity(test_case: unittest.TestCase, model: nn.Module, x: torch.Tensor) -> None:
    """Export a PyTorch model to ONNX (opset 17, legacy TorchScript) and verify ORT parity."""
    model.eval()
    with torch.no_grad():
        y_pt = model(x).cpu().numpy()

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "model.onnx")
        torch.onnx.export(
            model,
            x,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            dynamo=False,
        )
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        y_ort = session.run(["output"], {"input": x.cpu().numpy()})[0]
        max_diff = float(np.max(np.abs(y_pt - y_ort)))
        test_case.assertLessEqual(max_diff, 1e-4, f"PyTorch vs ORT diff too high: {max_diff}")

        # Verify dynamic batch_size > 1
        x_b2 = torch.cat([x, x], dim=0)
        with torch.no_grad():
            y_pt_b2 = model(x_b2).cpu().numpy()
        y_ort_b2 = session.run(["output"], {"input": x_b2.cpu().numpy()})[0]
        max_diff_b2 = float(np.max(np.abs(y_pt_b2 - y_ort_b2)))
        test_case.assertLessEqual(max_diff_b2, 1e-4, f"Batch=2 ORT diff too high: {max_diff_b2}")


class TestNoSNNDependencies(unittest.TestCase):
    def test_no_snn_references_in_models_or_requirements(self) -> None:
        forbidden = ("snntorch", "SpikingUNet", "SNNAutoencoder", "SpikingConvBlock", "SNN_Architecture")
        models_dir = REPO_ROOT / "models"
        for py_file in models_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, content, f"Forbidden SNN token '{token}' found in {py_file}")

        req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertNotIn("snntorch", req_text)


class TestStage1LightweightUNet(unittest.TestCase):
    def test_rgb_and_temporal_stack_shapes_bounds_and_gradients(self) -> None:
        from models.denoiser.model import LightweightUNet

        model = LightweightUNet(in_channels=3, out_channels=3, base_ch=16)
        x_128 = torch.rand(2, 3, 128, 128, requires_grad=True)
        y_128 = model(x_128)
        self.assertEqual(tuple(y_128.shape), (2, 3, 128, 128))
        self.assertGreaterEqual(float(y_128.detach().min()), 0.0)
        self.assertLessEqual(float(y_128.detach().max()), 1.0)
        y_128.mean().backward()
        self.assertIsNotNone(x_128.grad)
        self.assertTrue(torch.isfinite(x_128.grad).all())

        x_256 = torch.rand(1, 3, 256, 256)
        y_256 = model(x_256)
        self.assertEqual(tuple(y_256.shape), (1, 3, 256, 256))

        stack_model = LightweightUNet(in_channels=9, out_channels=3, base_ch=16)
        x_stack = torch.rand(1, 9, 128, 128)
        y_stack = stack_model(x_stack)
        self.assertEqual(tuple(y_stack.shape), (1, 3, 128, 128))

    def test_invalid_shapes_raise_value_error(self) -> None:
        from models.denoiser.model import LightweightUNet

        model = LightweightUNet(in_channels=3, out_channels=3, base_ch=16)
        with self.assertRaises(ValueError):
            model(torch.rand(1, 1, 128, 128))  # wrong channel count
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 126, 128))  # height not divisible by 4
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 0, 128))    # zero height

    def test_onnx_export_and_parity(self) -> None:
        from models.denoiser.model import LightweightUNet

        model = LightweightUNet(in_channels=3, out_channels=3, base_ch=16)
        _assert_onnx_parity(self, model, torch.rand(1, 3, 64, 64))


class TestStage2CNNAutoencoder(unittest.TestCase):
    def test_forward_bounds_gradients_and_validation(self) -> None:
        from models.detector.autoencoder import CNNAutoencoder

        model = CNNAutoencoder(in_channels=3, base_ch=16, latent_ch=16)
        x = torch.rand(2, 3, 128, 128, requires_grad=True)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 3, 128, 128))
        self.assertGreaterEqual(float(y.detach().min()), 0.0)
        self.assertLessEqual(float(y.detach().max()), 1.0)
        y.mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        with torch.no_grad():
            z = model.bottleneck(model.encoder(x.detach()))
        self.assertLess(z.numel(), x.numel())

        with self.assertRaises(ValueError):
            model(torch.rand(1, 1, 128, 128))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 132, 128))  # not divisible by 8
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 0, 128))    # zero height

    def test_onnx_export_and_parity(self) -> None:
        from models.detector.autoencoder import CNNAutoencoder

        model = CNNAutoencoder(in_channels=3, base_ch=16)
        _assert_onnx_parity(self, model, torch.rand(1, 3, 64, 64))


class TestStage3MobileNetV3Classifier(unittest.TestCase):
    def test_logits_calibration_temperature_and_gradients(self) -> None:
        from models.classifier.mobilenet_v3 import MobileNetV3Classifier

        with self.assertRaises(ValueError):
            MobileNetV3Classifier(num_classes=6, temperature=0.0)
        with self.assertRaises(ValueError):
            MobileNetV3Classifier(num_classes=6, temperature=-1.5)
        with self.assertRaises(ValueError):
            MobileNetV3Classifier(num_classes=6, temperature=float("nan"))
        with self.assertRaises(ValueError):
            MobileNetV3Classifier(num_classes=6, width_mult=float("inf"))

        model = MobileNetV3Classifier(in_channels=3, num_classes=6, width_mult=0.5, temperature=1.0)
        x = torch.rand(4, 3, 64, 64, requires_grad=True)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (4, 6))
        logits.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 0, 64))

        model.eval()
        with torch.no_grad():
            probs_t1 = model.predict_proba(x.detach())
            self.assertEqual(tuple(probs_t1.shape), (4, 6))
            self.assertTrue(torch.allclose(probs_t1.sum(dim=-1), torch.ones(4), atol=1e-5))

            warm = MobileNetV3Classifier(in_channels=3, num_classes=6, width_mult=0.5, temperature=3.0)
            reloaded = MobileNetV3Classifier(in_channels=3, num_classes=6, width_mult=0.5, temperature=1.0)
            reloaded.load_state_dict(warm.state_dict())
            self.assertAlmostEqual(float(reloaded.temperature), 3.0, places=5)
            reloaded.load_state_dict(model.state_dict(), strict=False)
            reloaded.temperature.fill_(3.0)
            reloaded.eval()
            probs_t3 = reloaded.predict_proba(x.detach())

        entropy_t1 = float(-(probs_t1 * torch.log(probs_t1.clamp_min(1e-8))).sum(dim=-1).mean())
        entropy_t3 = float(-(probs_t3 * torch.log(probs_t3.clamp_min(1e-8))).sum(dim=-1).mean())
        self.assertGreater(entropy_t3, entropy_t1)

    def test_onnx_export_and_parity(self) -> None:
        from models.classifier.mobilenet_v3 import MobileNetV3Classifier

        model = MobileNetV3Classifier(in_channels=3, num_classes=6, width_mult=0.5)
        _assert_onnx_parity(self, model, torch.rand(1, 3, 64, 64))


class TestDataCorruptionAndTrainingSmoke(unittest.TestCase):
    def test_deterministic_rgb_corruption(self) -> None:
        from models.denoiser.corruption import apply_gamma_speckle, apply_rayleigh_speckle, corrupt_image

        clean = np.full((64, 64, 3), 0.5, dtype=np.float32)
        out1 = corrupt_image(clean, rng=np.random.default_rng(123))
        out2 = corrupt_image(clean, rng=np.random.default_rng(123))
        self.assertEqual(out1.shape, (64, 64, 3))
        self.assertGreaterEqual(float(out1.min()), 0.0)
        self.assertLessEqual(float(out1.max()), 1.0)
        np.testing.assert_array_equal(out1, out2)

        with self.assertRaises(ValueError):
            apply_rayleigh_speckle(clean, scale=0.0)
        with self.assertRaises(ValueError):
            apply_gamma_speckle(clean, num_looks=0.0)

    def test_invalid_data_dir_raises_file_not_found(self) -> None:
        from models.denoiser.train import WeatherDenoiseDataset

        with self.assertRaises(FileNotFoundError):
            WeatherDenoiseDataset(image_dir="/tmp/definitely-missing-adas-dir-xyz")

    def test_denoiser_dataset_and_single_step(self) -> None:
        from models.denoiser.model import LightweightUNet
        from models.denoiser.train import WeatherDenoiseDataset, ssim_loss

        ds = WeatherDenoiseDataset(image_dir=None, num_synthetic=4, height=64, width=64, in_channels=3, seed=7)
        corrupted, clean = ds[0]
        self.assertEqual(tuple(corrupted.shape), (3, 64, 64))
        self.assertEqual(tuple(clean.shape), (3, 64, 64))
        self.assertGreaterEqual(float(corrupted.min()), 0.0)
        self.assertLessEqual(float(corrupted.max()), 1.0)

        model = LightweightUNet(in_channels=3, out_channels=3, base_ch=16)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        mse_fn = nn.MSELoss()
        x = corrupted.unsqueeze(0)
        y_true = clean.unsqueeze(0)
        opt.zero_grad()
        pred = model(x)
        loss = mse_fn(pred, y_true) + 0.5 * ssim_loss(pred, y_true)
        loss.backward()
        opt.step()
        self.assertTrue(torch.isfinite(loss))

    def test_detector_synthetic_batch_and_single_step(self) -> None:
        from models.detector.autoencoder import CNNAutoencoder
        from models.detector.train_cnn_autoencoder import generate_synthetic_road_batch

        batch = generate_synthetic_road_batch(batch_size=2, height=64, width=64, in_channels=3)
        self.assertEqual(tuple(batch.shape), (2, 3, 64, 64))
        self.assertGreaterEqual(float(batch.min()), 0.0)
        self.assertLessEqual(float(batch.max()), 1.0)

        model = CNNAutoencoder(in_channels=3, base_ch=16)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        opt.zero_grad()
        recon = model(batch)
        loss = nn.MSELoss()(recon, batch)
        loss.backward()
        opt.step()
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
