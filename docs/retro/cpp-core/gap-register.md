# Gap Register: `cpp-core`

**Current phase:** 6 — Closed (verified via ASan/TSan/UBSan, CMake/CTest, and compiled `adas_core` FFI checks)

## Perimeter
- **Paths in scope (`8` files, `640` lines):**
  - `src/cpp/CMakeLists.txt` (`66` lines)
  - `src/cpp/anomaly_calculus.hpp` (`45` lines)
  - `src/cpp/anomaly_calculus.cpp` (`87` lines)
  - `src/cpp/frame_queue.hpp` (`85` lines)
  - `src/cpp/sharp_fault_tolerance.hpp` (`65` lines)
  - `src/cpp/video_ingestor.hpp` (`51` lines)
  - `src/cpp/video_ingestor.cpp` (`87` lines)
  - `src/cpp/pybind_bridge.cpp` (`154` lines)
- **Entry points:**
  - `PYBIND11_MODULE(battlefield_core, m)` exposing `BattlefieldEngine` and `AnomalyCalculus` (`src/cpp/pybind_bridge.cpp:138-154`)
  - CMake build definition (`src/cpp/CMakeLists.txt`)
- **Direct callers:** `0` active Python callers in `src/python/` or `models/`; referenced only in `PRD.md:22` and `ARCHITECTURE.md:28,56` under legacy `src_cpp/` paths.
- **Blast radius:** Owns camera/video ingestion, thread-safe frame buffering, pixel-wise MSE heatmap computation, SHARP fault-tolerance state, and the `<33ms` (`>=30 FPS`) zero-copy C++/Python boundary.

## Register

| ID | Axis | Gap | Evidence | Forward fix | Severity | Effort | Status |
|---|---|---|---|---|---|---|---|
| G-001 | practice | Duplicate unterminated `#ifndef FRAME_QUEUE_HPP` blocks compilation | `src/cpp/frame_queue.hpp:1-3,85` | Remove duplicate `#ifndef`; add test compile under `-Werror` | P0 | S | done |
| G-002 | technology | Broken `CMakeLists.txt` paths (`include/`, `src/`), `.pyd` suffix, `ERROR_QUIET`, missing `Threads`/`Python3`/`OpenCV` link | `src/cpp/CMakeLists.txt:2,9-66` | Modernize to `adas_core`, `pybind11_add_module`, `find_package(OpenCV REQUIRED)`, `../python`, `Threads::Threads` | P0 | S | done |
| G-003 | practice | `std::terminate()` on destructor/restart after failed `cap.open()` | `src/cpp/video_ingestor.cpp:8-10,24-37,47-51` | Always `join()` joinable `ingestion_thread_` in `stop()`/`start()`; validate open synchronously | P0 | S | done |
| G-004 | practice | OOB `buf.shape` read & missing `strides`/dtype/dim validation in NumPy→`cv::Mat` | `src/cpp/pybind_bridge.cpp:42-58,101-102` | Pre-validate `ndim`/bounds/dtype before `c_style | forcecast`, clone to owned `cv::Mat` before GIL release | P0 | S | done |
| G-005 | practice | Missing `py::capsule` in `mat_to_numpy_zerocopy_*` causes full-frame copies & shared-buffer aliasing risk | `src/cpp/pybind_bridge.cpp:16-40,69-72,118-120` | Heap-allocate per-frame `cv::Mat` handle inside `py::capsule` `base` owner; remove shared member Mats | P0 | M | done |
| G-006 | thinking | Capacity-30 FIFO queue + 10ms stall adds up to ~1s latency (`<33ms` budget violated) | `src/cpp/frame_queue.hpp:27,31-37`, `src/cpp/pybind_bridge.cpp:75` | Default low-latency capacity (`4`) on `VideoIngestor`, move semantics, unlock before destroying evicted frame | P0 | S | done |
| G-007 | practice | GIL held across blocking `pop()`, `thread::join()`, and OpenCV compute | `src/cpp/pybind_bridge.cpp:87-123` | Release GIL via `py::gil_scoped_release` in `startStream`/`stopStream`/`~AdasEngine`/`processNextFrame` | P0 | S | done |
| G-008 | practice | `IsolatedMemoryQueue::stop()` unlocked `stopped_` race, non-restartable queue, `capacity==0` UB | `src/cpp/frame_queue.hpp:23-41,72-82` | Lock `mutex_` in `stop()`, reject `capacity==0`, check `stopped_` before pop, add `reset()`, notify in `clear()` | P0 | S | done |
| G-009 | practice | Data race on non-atomic `current_health_`/`scale_factor_` & `NaN` fail-open in `SHARPFaultTolerance` | `src/cpp/sharp_fault_tolerance.hpp:22,29,34-62` | Guard all state with `std::mutex`, derive `scale_factor` from state, add `getSnapshot()`, preserve `SELF_HEALING` on bad telemetry | P0 | S | done |
| G-010 | practice | Infinite 100% CPU spin on unreadable/unseekable video stream | `src/cpp/video_ingestor.cpp:58-67` | Check `cap.set()` return, sleep/backoff, abort after bounded consecutive failures (`30`) | P0 | S | done |
| G-011 | missing | Misleading `true` returns, hardcoded `15.0f` latency, & self-MSE masking failed recon (`PRD.md` raw bypass) | `src/cpp/video_ingestor.cpp:12-28`, `src/cpp/pybind_bridge.cpp:77-85,101-115` | Return real open status, measure `steady_clock` latency, return raw-frame pass-through on `None` `recon_input` | P1 | M | done |
| G-012 | practice | Untrusted `source` / negative `camera_index` & unbounded frame size in `VideoIngestor` | `src/cpp/video_ingestor.cpp:12-22,41-45,58-69` | Enforce canonical regular-file allowlist + media ext check, `0<=camera_index<=64`, `CAP_PROP` & frame `<=8192` + `CV_8U` checks | P1 | S | done |
| G-013 | practice | `AnomalyCalculus` mis-scales `CV_16U`/`CV_32FC4`, crashes 2/4ch `cvtColor`/`minMaxLoc`, leaks stale outs | `src/cpp/anomaly_calculus.cpp:8-38,55-82` | Release out-params on empty, validate `dims==2`/depth/channels/`checkRange` + overflow check, grayscale before float widen, add `computeBinaryAnomalyMask` | P1 | M | done |
| G-014 | missing | Unreachable `OFFLINE_RESILIENT`, unused `target_latency_ms_`/`frame_drop_rate_`, silent drops & inflated FPS | `src/cpp/sharp_fault_tolerance.hpp:17,24,28`, `src/cpp/video_ingestor.cpp:69-71` | Wire `setOffline()` + `dropped_count()` + `target_latency_ms_` (`33.0f`); count frames only when `push()` succeeds | P2 | S | done |
| G-015 | missing | Zero C++ unit tests, compiler warnings (`-Wall -Wextra`), or ASan/UBSan checks | `src/cpp/` | Added `tests/cpp/test_cpp_core.cpp` + CTest (`-Wall -Wextra -Werror`, ASan/TSan/UBSan) and verified compiled `adas_core` FFI/video behavior | P1 | M | done |
| G-016 | thinking | Legacy `battlefield_core` / `BattlefieldEngine` naming, dead `numpy_to_mat`, missing `const`/headers | `src/cpp/pybind_bridge.cpp:42-50,63,138`, `src/cpp/anomaly_calculus.hpp:29,34,39` | Renamed to `adas_core` / `AdasEngine`, deleted dead `numpy_to_mat`, added `const`, bound all `AnomalyCalculus` methods | P3 | S | done |

## Phase 6 Closure Delta
- **Baseline findings:** `21` deduplicated audit findings (`10` P0, `8` P1, `3` P2/P3); `CMakeLists.txt` failed configure and `frame_queue.hpp` failed `clang++` syntax check; `0` tests.
- **Post-fix state:** `16/16` register rows `done`. `test_cpp_core` passed `6,069` checks under ASan+UBSan (`-Wall -Wextra -Werror`), `1,583` checks under TSan+UBSan, and `1/1` via CTest (`0.53s`). `adas_core` compiled and linked cleanly (`OpenCV 5.0.0`, `pybind11 3.0.4`, `Python 3.11.15` & `3.13.13` CMake probe) and passed end-to-end Python FFI, security allowlist, `NaN`/overflow, raw pass-through, and concurrent `start_stream`/`stop_stream` checks.
- **Note:** `src/python/tactical_logic.py` and `src/python/sharp_resilience.py` sit outside the `cpp-core` slice perimeter and remain unintegrated with `adas_core`.

*Artifacts:* [baseline-audit.md](file:///Users/shawnsc/Projects/adas/docs/retro/cpp-core/baseline-audit.md) | [reconstructed-spec.md](file:///Users/shawnsc/Projects/adas/docs/retro/cpp-core/reconstructed-spec.md)
