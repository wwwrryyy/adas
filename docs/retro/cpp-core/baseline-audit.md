# Baseline Audit: `cpp-core`

**Slice:** `src/cpp/` (`8` files, `640` lines)  
**Baseline Commit:** `7abbc46` / `b30bff0` (read-only audit prior to any edits)  
**Reviewers:** `cpp-reviewer`, `security-reviewer`, `silent-failure-hunter`, `type-design-analyzer`, `performance-optimizer`

## Recon Snapshot
- **Language & Build:** C++17 (`src/cpp/CMakeLists.txt`, CMake `>= 3.14`)
- **CMake Configure Check (`cmake 4.4.2`, `AppleClang 21.0.0.21000401`):** **FAILED**
  ```text
  CMake Error at CMakeLists.txt:51 (add_library):
    Cannot find source file:
      src/pybind_bridge.cpp
  CMake Error at CMakeLists.txt:51 (add_library):
    No SOURCES given to target: battlefield_core
  ```
- **Syntax Check (`clang++ -std=c++17 -Wall -Wextra -fsyntax-only -x c++`):**
  - `src/cpp/frame_queue.hpp:1:2: error: unterminated conditional directive`
  - `src/cpp/sharp_fault_tolerance.hpp:28:11: warning: private field 'target_latency_ms_' is not used`
- **Tests / Coverage / Lint / CI:** `0` C++ tests, coverage `N/A`, no linter (`clang-tidy`/`cppcheck`) or CI configured, `0` `TODO`/`FIXME`/`HACK` markers in `src/cpp/`.

## Deduplicated Reviewer Findings

### P0 — Build Blockers, Crashes, UB, and Budget-Breaking Hot-Path Bugs
1. **Unterminated `#ifndef` guard breaks compilation** (`src/cpp/frame_queue.hpp:1-3,85`) — Duplicate `#ifndef FRAME_QUEUE_HPP` at lines `1–2` with one `#endif` at line `85` fails any translation unit including `frame_queue.hpp`.
2. **Broken `CMakeLists.txt` paths, discovery, linking, and platform target** (`src/cpp/CMakeLists.txt:2,9-66`) — References nonexistent `include/`, `src/*.cpp`, and `../src_python`, hardcodes Windows `SUFFIX ".pyd"` and `*.lib` globbing, uses bare `python` with `ERROR_QUIET`, and omits `pybind11::module`, `Python3::Module`, `OpenCV` required linkage, and `Threads::Threads`.
3. **`std::terminate()` crash on failed `VideoCapture::open()` or restart** (`src/cpp/video_ingestor.cpp:8-10,24-37,47-51`) — When `!cap.isOpened()`, `ingestionLoop()` sets `is_running_ = false` and returns while `ingestion_thread_` remains `joinable()`. `stop()` returns early if `!is_running_` (`:31`) without joining, so `~VideoIngestor()` or a subsequent `start()` triggers `std::terminate()`.
4. **OOB `buf.shape` reads & missing `strides`/channel validation in NumPy→`cv::Mat`** (`src/cpp/pybind_bridge.cpp:42-58,101-102`) — `numpy_to_mat` and `numpy_float_to_mat` index `buf.shape[0]`/`buf.shape[1]` without checking `buf.ndim >= 2`, ignore `buf.strides` (overflowing non-contiguous/strided/negative-stride buffers), narrow `py::ssize_t` to `int`, and mis-map multi-channel `float` or `0`/`4`-channel `uint8` arrays.
5. **Hidden full-frame deep copies & aliasing risk in `mat_to_numpy_zerocopy_*`** (`src/cpp/pybind_bridge.cpp:16-40,69-72,118-120`) — Omitting a `py::capsule` `base` owner causes pybind11 to call `PyArray_NewCopy_`, deep-copying 3 full-frame arrays per frame; attaching a capsule to shared `current_*` member `cv::Mat`s would also risk cross-frame overwrites without per-frame ownership.
6. **30-frame FIFO backlog + 10ms producer stall violates `<33ms` budget** (`src/cpp/frame_queue.hpp:19,27,29-61`, `src/cpp/pybind_bridge.cpp:75`, `src/cpp/video_ingestor.cpp:56-69`) — Unpaced file decoding fills `capacity = 30`, adding up to `~1s` of stale frames plus a 10ms `cv_push_.wait_for` stall per frame.
7. **Python GIL held across blocking `pop()`, `thread::join()`, and OpenCV compute** (`src/cpp/pybind_bridge.cpp:87-123`) — No `py::gil_scoped_release` anywhere, freezing all Python threads during 20ms waits, `cap.open()`/`read()` shutdown joins, and MSE/colormap passes.
8. **Condvar lost-wakeup race & zero-capacity unbounded growth** (`src/cpp/frame_queue.hpp:23-24,27,31-41,49-54,72-76`) — `stop()` mutates `stopped_` without locking `mutex_`; `capacity == 0` breaks `size() <= capacity_` and causes div-by-zero in `pybind_bridge.cpp:114`.
9. **Data race on non-atomic `SHARPFaultTolerance` state** (`src/cpp/sharp_fault_tolerance.hpp:22,29,34-62`) — `current_health_` and `scale_factor_` are non-atomic while sibling telemetry fields are `std::atomic`.
10. **Infinite CPU spin on unreadable/unseekable video** (`src/cpp/video_ingestor.cpp:58-67`) — `!read_success || frame.empty()` tight-loops `cap.set(cv::CAP_PROP_POS_FRAMES, 0)` without checking return value, sleeping, or capping retries.

### P1 — High (Silent Failures, Type Confusion, Misleading APIs, Stale Buffers)
11. **Misleading `true` returns & swallowed open/stream failures** (`src/cpp/video_ingestor.cpp:12-28,47-51`, `src/cpp/pybind_bridge.cpp:77-85,92-96`) — `openSource`, `openCamera`, and `startStream` ignore validation and always return `true`; `processNextFrame` conflates timeout with dead stream.
12. **Hardcoded `15.0f` latency & miswired `mean_mse` telemetry** (`src/cpp/pybind_bridge.cpp:114-115`, `src/cpp/sharp_fault_tolerance.hpp:39,42`) — Latency thresholds (`>35ms`, `>50ms`) never fire; `mean_mse` anomaly scores are passed as `noise_level`.
13. **Silent raw-raw self-comparison masks missing reconstruction** (`src/cpp/pybind_bridge.cpp:101-105`) — Empty `recon_input` clones `current_raw_frame_`, running full MSE/blur/colormap to output `mean_mse == 0.0f` instead of an explicit pass-through bypass.
14. **Untrusted `source` string & `camera_index` forwarded to `cv::VideoCapture::open()`** (`src/cpp/pybind_bridge.cpp:77-85`, `src/cpp/video_ingestor.cpp:12-22,41-45`) — No path/index validation, backend pinning, or frame resolution bounds (`OOM` risk).
15. **Broken pixel-type normalization & uncaught `cv::Exception` in `AnomalyCalculus`** (`src/cpp/anomaly_calculus.cpp:15-38,60,82`) — Mis-scales `CV_16U` and `CV_32FC4` by `1/255.0`, crashes `COLOR_BGR2GRAY` on 2/4-channel inputs, crashes `minMaxLoc` on multi-channel inputs, and widens `CV_8UC3` to `CV_32FC3` before grayscale conversion.
16. **Stale output matrices on empty-input early returns** (`src/cpp/anomaly_calculus.cpp:8-10,56`, `src/cpp/pybind_bridge.cpp:71-72`) — Empty inputs return without clearing `heatmap_out`/`visual_heatmap`.
17. **Non-restartable queue & concurrent `start()`/config races** (`src/cpp/frame_queue.hpp:24,31-39,72-76`, `src/cpp/video_ingestor.cpp:12-37,41-45`) — `stop()` permanently latches `stopped_ = true`; `open*`/`start()`/`stop()` lack mutex synchronization; timeout + concurrent `stop()` evicts a buffered frame before returning `false`.
18. **`NaN`/negative telemetry fails open to `NOMINAL` & `OFFLINE_RESILIENT` unreachable** (`src/cpp/sharp_fault_tolerance.hpp:17,23-29,34-62`) — IEEE `NaN > threshold` evaluates `false` (`NOMINAL`); `frame_drop_rate_`, `target_latency_ms_`, `OFFLINE_RESILIENT`, and `scale_factor_` have no active effect.

### P2–P3 — Medium & Low (Observability, Hygiene, Optimization)
19. **Unused `mse_threshold_` & partial Python bindings** (`src/cpp/anomaly_calculus.hpp:15,41-42`, `src/cpp/pybind_bridge.cpp:150-153`) — `mse_threshold_` is never read; `AnomalyCalculus` compute methods are unbound.
20. **Silent frame drops & inflated FPS/ingested counters** (`src/cpp/frame_queue.hpp:34-36`, `src/cpp/video_ingestor.cpp:69-71`) — `push()` drops oldest without telemetry; `total_frames_ingested_` increments even when `push()` returns `false`.
21. **Unconditional `COLORMAP_JET`, missing `clear()` notify, dead code & hygiene** (`src/cpp/pybind_bridge.cpp:42-50,111`, `src/cpp/frame_queue.hpp:78-82`, `src/cpp/anomaly_calculus.hpp:29,34,39`, `src/cpp/video_ingestor.cpp:53,73`) — `COLORMAP_JET` runs unconditionally; `clear()` omits `cv_push_.notify_all()`; missing `<algorithm>` and `const` qualifiers; uses `high_resolution_clock` and `ssize_t`; unused `numpy_to_mat` and redundant `<vector>`/`<chrono>`/`<iostream>`/`<memory>` includes.
