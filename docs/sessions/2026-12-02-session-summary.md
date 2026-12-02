# Session Summary — 2026-12-02

## Objective & Scope
Established project onboarding and ECC governance, migrated the ADAS perception models from statically unrolled SNNs (`snnTorch`) to single-pass (`T=1`) lightweight RGB CNNs, and completed the `src/cpp/` brownfield retrospective (Phases 0–6) including full C++17 build, concurrency, security, and pybind11 zero-copy fixes.

## Completed Work

### 1. Project Onboarding & Governance
- Created [`CLAUDE.md`](../../CLAUDE.md) (`30` lines) documenting Python/C++ stack, module layout, conventions, build/test commands, and safety constraints.
- Audited installed ECC components (`agent-sort`) against the Python/C++ stack.

### 2. Model Stack Migration: SNN → Single-Pass Lightweight RGB CNN (`T=1`)
- **Stage 1 Denoiser ([`models/denoiser/`](../../models/denoiser/)):** Replaced `SpikingUNet` with [`LightweightUNet`](../../models/denoiser/model.py) (`Conv2d + BatchNorm2d + SiLU` + nearest-neighbor upsampling, RGB default `in_channels=3`, temporal-stack capable), fixed deterministic RNG in [`corruption.py`](../../models/denoiser/corruption.py), renamed `DespeckleDataset` → `WeatherDenoiseDataset` in [`train.py`](../../models/denoiser/train.py), and updated [`export.py`](../../models/denoiser/export.py) / [`validate.py`](../../models/denoiser/validate.py) for ONNX opset 17 + multi-batch ORT parity.
- **Stage 2 Anomaly Autoencoder ([`models/detector/`](../../models/detector/)):** Replaced `SNNAutoencoder` with compressed `8x`-downsampled [`CNNAutoencoder`](../../models/detector/autoencoder.py) (`in_channels=3, base_ch=16, latent_ch=16`); renamed `train_snn_autoencoder.py` → [`train_cnn_autoencoder.py`](../../models/detector/train_cnn_autoencoder.py) fixing the broken `SNN_Architecture` import and adding CPU ONNX export + ORT parity verification.
- **Stage 3 Hazard Classifier ([`models/classifier/`](../../models/classifier/)):** Implemented [`MobileNetV3Classifier`](../../models/classifier/mobilenet_v3.py) with depthwise separable inverted residuals, `ReduceMean` pooling, logit `forward()`, and `register_buffer`-backed positive finite `temperature` in `predict_proba()`.
- **Dependencies & Docs:** Replaced `snntorch>=0.7.0` with `onnx>=1.15.0` and bumped `torch>=2.5.0` in [`requirements.txt`](../../requirements.txt); synced [`PRD.md`](../../PRD.md), [`ARCHITECTURE.md`](../../ARCHITECTURE.md), and [`README.md`](../../README.md).
- **Tests:** Added [`tests/test_cnn_models.py`](../../tests/test_cnn_models.py) (`12` `unittest` cases).

### 3. `src/cpp/` Brownfield Retrospective & Fixes (Phases 0–6)
- Recorded [`baseline-audit.md`](../retro/cpp-core/baseline-audit.md), [`reconstructed-spec.md`](../retro/cpp-core/reconstructed-spec.md), and [`gap-register.md`](../retro/cpp-core/gap-register.md) (`16/16` register rows `done`).
- Fixed [`frame_queue.hpp`](../../src/cpp/frame_queue.hpp) (unterminated `#ifndef`, `capacity == 0` guard, move `push`, `reset()`, locked `stop()`, `clear()` wakeup, `dropped_count()`).
- Fixed [`sharp_fault_tolerance.hpp`](../../src/cpp/sharp_fault_tolerance.hpp) (`std::mutex` protection, derived `getScaleFactor()`, atomic `getSnapshot()`, `NaN`/negative fail-safe preserving `SELF_HEALING`, `OFFLINE_RESILIENT`).
- Fixed [`anomaly_calculus.hpp`](../../src/cpp/anomaly_calculus.hpp) / [`anomaly_calculus.cpp`](../../src/cpp/anomaly_calculus.cpp) (depth check before `cvtColor`, `NaN`/`Inf` & overflow checks, grayscale-before-float optimization, output release on empty, `computeBinaryAnomalyMask`).
- Fixed [`video_ingestor.hpp`](../../src/cpp/video_ingestor.hpp) / [`video_ingestor.cpp`](../../src/cpp/video_ingestor.cpp) (canonical regular-file allowlist & media extension check, camera/stream bounds, `std::terminate()` & lock-inversion fixes, bounded read retries, `steady_clock`).
- Fixed [`pybind_bridge.cpp`](../../src/cpp/pybind_bridge.cpp) (renamed to `adas_core` / `AdasEngine`, `py::capsule` zero-copy ownership, pre-cast NumPy validation, GIL release, `steady_clock` telemetry, `None` raw-frame pass-through, bound all `AnomalyCalculus` methods).
- Fixed [`CMakeLists.txt`](../../src/cpp/CMakeLists.txt) (CMake `3.15+`, `CMP0094 NEW`, `Python3_FIND_STRATEGY LOCATION`, `PYBIND11_FINDPYTHON ON`, `Threads::Threads`, `OpenCV REQUIRED`, CTest target [`tests/cpp/test_cpp_core.cpp`](../../tests/cpp/test_cpp_core.cpp)).

## Verification Snapshot
- **Python tests:** `python -m unittest discover -s tests -v` (`battlefield` Python 3.11.15) — `12/12` passed (`0.932s`).
- **C++ ASan + UBSan:** `test_cpp_core` (`-std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined`) — `6,069` checks passed.
- **C++ TSan + UBSan:** `test_cpp_core` (`-std=c++17 -Wall -Wextra -Werror -fsanitize=thread,undefined`) — `1,583` checks passed.
- **CMake + CTest + `adas_core` Link:** Built `adas_core.cpython-311-darwin.so` cleanly (`OpenCV 5.0.0`, `pybind11 3.0.4`); `ctest` passed `1/1` (`0.53s`), plus end-to-end FFI/security allowlist/overflow/concurrent stream checks.

## Next Session Priorities
1. **Slice 2 (`src/python/`):** Run `brownfield-retrospective` & refactor [`tactical_logic.py`](../../src/python/tactical_logic.py) (replace legacy battlefield labels with ADAS road-hazard classes) and [`sharp_resilience.py`](../../src/python/sharp_resilience.py) (replace `battlefield_telemetry.db` & `toggle_simulated_connection()`), wiring `adas_core` end-to-end.
2. **Weather Corruptions:** Replace multiplicative speckle in [`corruption.py`](../../models/denoiser/corruption.py) with rain/fog/snow/turbidity synthesis.
3. **Training, Export & Latency Validation:** Train on real ADAS datasets, build unified export/calibration + `test_latency.py` (`<33ms`) and `test_fallback.py`, and backfill ADRs in `docs/adr/`.
