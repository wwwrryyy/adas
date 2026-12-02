# Project Instructions

## Tech Stack
- **Python 3.10+**: `torch>=2.0.0`, `onnx>=1.15.0`, `onnxruntime>=1.15.0`, `opencv-python>=4.8.0`, `pybind11>=2.10.0`, `numpy>=1.24.0`, `pillow>=9.5.0`, `matplotlib>=3.7.0`, stdlib `sqlite3` (`requirements.txt`). Note: `dearpygui>=1.9.0` is listed in `requirements.txt` but unused in source.
- **C++17**: CMake 3.14+, OpenCV, `pybind11` (`src/cpp/`).

## Project Structure
- `models/denoiser/` — Stage 1 single-pass RGB `LightweightUNet` (`model.py`), deterministic corruption (`corruption.py`), `train.py`, `validate.py`, `export.py` (ONNX opset 17).
- `models/detector/` — Stage 2 single-pass RGB `CNNAutoencoder` (`autoencoder.py`) and `train_cnn_autoencoder.py`.
- `models/classifier/` — Stage 3 `MobileNetV3Classifier` (`mobilenet_v3.py`) for 64x64 RGB ROI classification.
- `src/cpp/` — C++17 `VideoIngestor`, `IsolatedMemoryQueue`, `AnomalyCalculus`, `SHARPFaultTolerance`, `pybind11` bridge (`AdasEngine` / `adas_core` in `pybind_bridge.cpp`), and `CMakeLists.txt`.
- `src/python/` — `TacticalDecisionLogic` (`tactical_logic.py`) and `SHARPOfflineResilienceManager` (`sharp_resilience.py`).
- `tests/` — `test_cnn_models.py` (Python `unittest` + ONNX parity) and `tests/cpp/test_cpp_core.cpp` (C++17 queue & SHARP tests via CTest).
- **Still missing vs `PRD.md` / `ARCHITECTURE.md`**: `export/onnx_exporter.py`, `calibration_data/`, `validation_suite.py`, `tests/test_latency.py`, `tests/test_fallback.py`, and CI config.

## Code Style & Conventions
- **Python**: `snake_case` files/functions, `PascalCase` classes; `models/denoiser/` uses script-local bare imports (must be invoked from `models/denoiser/` today).
- **C++**: `snake_case` files/members with trailing `_` on private fields, `PascalCase` classes, `camelCase` methods, `#ifndef ..._HPP` header guards, C++17.
- **Error Handling**: Currently minimal (no `try`/`except`/`catch` blocks; C++ returns `bool` flags). New code must enforce fail-safe boundaries without swallowing errors.
- **Git**: History is too shallow (2 commits on `main`) to infer PR/branch norms; latest commit uses Conventional Commits (`docs: add simple README`).

## Build, Run & Testing
- **Environment**: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- **Denoiser CLI** (from repo root or `models/denoiser/`): `python models/denoiser/train.py`, `python models/denoiser/export.py`, `python models/denoiser/validate.py`
- **C++ Build & Tests**: `cmake -S src/cpp -B build && cmake --build build && ctest --test-dir build --output-on-failure` (builds `adas_core` into `src/python/` and runs `test_cpp_core`).
- **Python Tests**: `python -m unittest discover -s tests -v` (PyTorch + ONNX parity tests in `tests/test_cnn_models.py`). Lint / Typecheck / CI are **not yet configured**.

## Canonical Docs & Safety Constraints
- **Requirements (`PRD.md`)**: `<33ms` end-to-end latency (`>=30 FPS`), ISO 26262 ASIL-B target, raw frame pass-through on CNN failure/timeout, thermal degradation support.
- **Architecture Map (`ARCHITECTURE.md`)**: Single-pass (`T=1`) RGB CNN pipeline and export deliverables.
