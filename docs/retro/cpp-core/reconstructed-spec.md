# Reconstructed Specification: `cpp-core`

Mined from `src/cpp/*` at commit `7abbc46` / `b30bff0` (prior to Phase 5 fixes).

## Behavioral Specification (Current Code)

### Requirements
- **IsolatedMemoryQueue.push** (`src/cpp/frame_queue.hpp:29-45`): WHEN `push(item, timeout_ms=10)` is called, acquire `mutex_`, wait up to `timeout_ms` for `queue_.size() < capacity_ || stopped_`, pop front item on timeout if non-empty, return `false` if `stopped_`, else enqueue `item`, notify `cv_pop_`, and return `true`.
- **IsolatedMemoryQueue.pop** (`src/cpp/frame_queue.hpp:47-61`): WHEN `pop(item, timeout_ms=50)` is called, wait up to `timeout_ms` for `!queue_.empty() || stopped_`; return `false` on timeout or `stopped_ && queue_.empty()`; else move front item out, pop, notify `cv_push_`, and return `true`.
- **IsolatedMemoryQueue.stop/clear** (`src/cpp/frame_queue.hpp:63-82`): `stop()` sets `stopped_ = true` permanently and notifies both condvars; `clear()` swaps `queue_` under `mutex_` without notifying producers.
- **VideoIngestor.openSource/openCamera** (`src/cpp/video_ingestor.cpp:12-22`): Record `source_path_` / `camera_index_` and `is_camera_` and unconditionally return `true` without validating or opening `cv::VideoCapture`.
- **VideoIngestor.start/stop/ingestionLoop** (`src/cpp/video_ingestor.cpp:8-10,24-83`): `start()` spawns `ingestionLoop` if `!is_running_`; `ingestionLoop` opens `VideoCapture`, logs to `std::cerr` and exits on failure, loops reading frames (rewinding files to frame `0` on failure, sleeping `10ms` on camera failure), pushes to `frame_queue_`, and computes `current_fps_` every `>= 1.0s`. `stop()` returns early if `!is_running_`, else stops queue and joins thread.
- **AnomalyCalculus** (`src/cpp/anomaly_calculus.cpp:7-87`): `computePixelwiseMSE` returns `0.0f` on empty input (leaving `heatmap_out` untouched), scales non-`CV_32F`/`CV_32FC3` by `1/255.0`, resizes `recon_float` to `raw_float`, converts multi-channel inputs via `COLOR_BGR2GRAY`, computes `5x5` Gaussian-smoothed squared difference, and returns frame mean. `generateVisualHeatmap` scales by `255.0 / std::max(max_val, 0.25)` with optional `COLORMAP_JET`. `getAnomalyStats` zeros stats on empty input else returns mean, max, and max location.
- **SHARPFaultTolerance** (`src/cpp/sharp_fault_tolerance.hpp:13-63`): Starts in `NOMINAL` (`scale_factor_ = 1`). `updateTelemetry` transitions to `SELF_HEALING` (`scale_factor_ = 2`) if `queue_fill_ratio > 0.85f || latency_ms > 50.0f`, else `DEGRADED_ADAPTIVE` if `queue_fill_ratio > 0.60f || latency_ms > 35.0f || noise_level > 0.15f`, else `NOMINAL`.
- **BattlefieldEngine / pybind11** (`src/cpp/pybind_bridge.cpp:16-154`): Exposes `BattlefieldEngine` and `AnomalyCalculus` in module `battlefield_core`. `start_stream` delegates to `VideoIngestor` and returns `True`; `process_next_frame` polls 20ms, clones raw frame if `recon_input` is empty, computes MSE + `COLORMAP_JET`, calls `sharp_.updateTelemetry(queue_fill, 15.0f, mean_mse)`, and returns `(True, raw, mse, visual, mean_mse)`.

### Invariants (and Current Status)
- **Buildability & include-guard integrity** (`frame_queue.hpp:1-3,85`, `CMakeLists.txt:41,51-62`): **VIOLATED / UNTESTED** — Duplicate `#ifndef FRAME_QUEUE_HPP` and nonexistent `include/`/`src/` paths block compilation.
- **Bounded queue capacity (`size() <= capacity_`)** (`frame_queue.hpp:27-41`): **VIOLATED (`capacity == 0`) / UNTESTED** — `capacity == 0` stalls `push()` and grows queue to `1 > 0`.
- **Condvar synchronization & wakeup safety** (`frame_queue.hpp:72-82`): **VIOLATED / UNTESTED** — `stop()` writes `stopped_` unlocked; `clear()` omits `cv_push_.notify_all()`.
- **VideoIngestor safe destruction & restartability** (`video_ingestor.cpp:8-10,24-37,47-51`): **VIOLATED / UNTESTED** — Failed `cap.open()` leaves `ingestion_thread_` joinable while `is_running_ == false`, causing `std::terminate()`; `stop()` permanently kills `frame_queue_`.
- **Zero-copy inter-language bridge & input shape safety** (`pybind_bridge.cpp:16-58`): **VIOLATED / UNTESTED** — Missing `base` capsule forces pybind11 deep copies; `numpy_*_to_mat` lacks `ndim`/stride/channel validation.
- **SHARP health thread safety & adaptive effect** (`sharp_fault_tolerance.hpp:17-62`, `pybind_bridge.cpp:115`): **VIOLATED / UNTESTED** — Non-atomic `current_health_`/`scale_factor_` race; `OFFLINE_RESILIENT` unreachable; `scale_factor_` unused; latency hardcoded to `15.0f`.

## Git Archaeology
- **History (`git log --stat --oneline -- src/cpp`):** Single commit `7abbc46` (*"Initial commit: ADAS adverse weather perception SNN pipeline"*, `8` files, `640` insertions).
- **Reverts / Churn / Dead ends:** `0` reverts, `0` multi-commit churn; migrated directly from a legacy `battlefield_core` codebase (`CMakeLists.txt:2`, `pybind_bridge.cpp:63,138`), leaving mismatched directory expectations (`include/`, `src/`, `../src_python`, `.pyd`).

## Undocumented Decision Inventory
*(Decisions frozen in code with no ADR — to be reconciled in Phase 4 without backfilling ADRs here.)*
1. `pybind11` shared extension (`battlefield_core`) vs pure-C++ runtime or IPC.
2. OpenCV `cv::VideoCapture` with looping file playback vs automotive GMSL2 / MIPI CSI-2 SDK (`PRD.md:13`).
3. Drop-oldest bounded `IsolatedMemoryQueue` (default capacity `30`) vs latest-frame ring buffer.
4. Grayscale reduction + `5x5` Gaussian blur (`sigma=1.5`) + `0.25` upper-bound clamp + `COLORMAP_JET` in `AnomalyCalculus`.
5. SHARP heuristic thresholds (`queue > 0.60/0.85`, `latency > 35/50ms`, `noise > 0.15`) vs `target_latency_ms_ = 33.3f`.
6. Raw-vs-raw self-comparison on empty `recon_input` vs explicit raw pass-through bypass.
