#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "anomaly_calculus.hpp"
#include "sharp_fault_tolerance.hpp"
#include "video_ingestor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

constexpr py::ssize_t kMaxBridgeDimension = 8192;
constexpr size_t kMaxQueueCapacity = 1024;
constexpr int kMaxPollTimeoutMs = 5000;

py::capsule makeMatOwnerCapsule(cv::Mat mat) {
    auto heap_mat = std::make_unique<cv::Mat>(std::move(mat));
    py::capsule owner(heap_mat.get(), [](void* ptr) {
        delete static_cast<cv::Mat*>(ptr);
    });
    heap_mat.release();
    return owner;
}

py::array_t<uint8_t> matToNumpyZerocopyU8(const cv::Mat& mat) {
    if (mat.empty()) {
        return py::array_t<uint8_t>();
    }
    if (mat.dims != 2 || mat.depth() != CV_8U) {
        throw std::invalid_argument("Expected non-empty 2D CV_8U cv::Mat");
    }

    cv::Mat owned = mat;
    std::vector<py::ssize_t> shape;
    std::vector<py::ssize_t> strides;

    if (owned.channels() == 1) {
        shape = {static_cast<py::ssize_t>(owned.rows), static_cast<py::ssize_t>(owned.cols)};
        strides = {static_cast<py::ssize_t>(owned.step[0]), static_cast<py::ssize_t>(owned.step[1])};
    } else {
        shape = {
            static_cast<py::ssize_t>(owned.rows),
            static_cast<py::ssize_t>(owned.cols),
            static_cast<py::ssize_t>(owned.channels()),
        };
        strides = {
            static_cast<py::ssize_t>(owned.step[0]),
            static_cast<py::ssize_t>(owned.step[1]),
            static_cast<py::ssize_t>(owned.elemSize1()),
        };
    }

    const uint8_t* data_ptr = owned.data;
    py::capsule owner = makeMatOwnerCapsule(std::move(owned));
    return py::array_t<uint8_t>(shape, strides, data_ptr, owner);
}

py::array_t<float> matToNumpyZerocopyF32(const cv::Mat& mat) {
    if (mat.empty()) {
        return py::array_t<float>();
    }
    if (mat.dims != 2 || mat.type() != CV_32FC1) {
        throw std::invalid_argument("Expected non-empty 2D CV_32FC1 cv::Mat");
    }

    cv::Mat owned = mat;
    std::vector<py::ssize_t> shape = {
        static_cast<py::ssize_t>(owned.rows),
        static_cast<py::ssize_t>(owned.cols),
    };
    std::vector<py::ssize_t> strides = {
        static_cast<py::ssize_t>(owned.step[0]),
        static_cast<py::ssize_t>(owned.step[1]),
    };

    const float* data_ptr = reinterpret_cast<const float*>(owned.data);
    py::capsule owner = makeMatOwnerCapsule(std::move(owned));
    return py::array_t<float>(shape, strides, data_ptr, owner);
}

void validateArrayDims(
    const py::array& raw_arr,
    py::ssize_t& rows,
    py::ssize_t& cols,
    py::ssize_t& channels,
    bool allow_four_channels
) {
    const py::ssize_t ndim = raw_arr.ndim();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("Array must be 2D (H, W) or 3D (H, W, C)");
    }

    rows = raw_arr.shape(0);
    cols = raw_arr.shape(1);
    if (rows <= 0 || cols <= 0 || rows > kMaxBridgeDimension || cols > kMaxBridgeDimension) {
        throw std::invalid_argument("Array spatial dimensions out of bounds");
    }

    channels = (ndim == 3) ? raw_arr.shape(2) : 1;
    const bool valid_ch = (channels == 1 || channels == 3 || (allow_four_channels && channels == 4));
    if (!valid_ch) {
        throw std::invalid_argument("Unsupported channel count");
    }
}

cv::Mat numpyFloatToOwnedMat(const py::object& obj) {
    if (!py::isinstance<py::array>(obj)) {
        throw std::invalid_argument("Expected a NumPy array");
    }
    const py::array raw_arr = py::reinterpret_borrow<py::array>(obj);
    py::ssize_t rows = 0;
    py::ssize_t cols = 0;
    py::ssize_t channels = 0;
    validateArrayDims(raw_arr, rows, cols, channels, false);

    const char kind = raw_arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw std::invalid_argument("Unsupported NumPy dtype; expected real numeric array");
    }

    // Convert to contiguous float32 only after bounds validation to prevent pre-check OOM.
    const auto contiguous = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(raw_arr);
    if (!contiguous) {
        throw std::invalid_argument("Could not convert input array to contiguous float32");
    }
    const py::buffer_info buf = contiguous.request();
    if (buf.ptr == nullptr || buf.size <= 0) {
        throw std::invalid_argument("Input array buffer is empty");
    }
    const int cv_type = (channels == 3) ? CV_32FC3 : CV_32FC1;
    return cv::Mat(static_cast<int>(rows), static_cast<int>(cols), cv_type, buf.ptr).clone();
}

cv::Mat numpyImageToOwnedMat(const py::object& obj) {
    if (!py::isinstance<py::array>(obj)) {
        throw std::invalid_argument("Expected a NumPy array");
    }
    const py::array raw_arr = py::reinterpret_borrow<py::array>(obj);
    py::ssize_t rows = 0;
    py::ssize_t cols = 0;
    py::ssize_t channels = 0;
    validateArrayDims(raw_arr, rows, cols, channels, true);

    const char kind = raw_arr.dtype().kind();
    const py::ssize_t itemsize = raw_arr.dtype().itemsize();
    if (kind == 'u' && itemsize == 1) {
        const auto contiguous = py::array_t<uint8_t, py::array::c_style>::ensure(raw_arr);
        if (!contiguous) {
            throw std::invalid_argument("Could not convert uint8 array to C-contiguous layout");
        }
        const py::buffer_info buf = contiguous.request();
        if (buf.ptr == nullptr || buf.size <= 0) {
            throw std::invalid_argument("Input uint8 array buffer is empty");
        }
        const int cv_type = (channels == 4) ? CV_8UC4 : (channels == 3 ? CV_8UC3 : CV_8UC1);
        return cv::Mat(static_cast<int>(rows), static_cast<int>(cols), cv_type, buf.ptr).clone();
    }
    if (kind == 'u' && itemsize == 2) {
        const auto contiguous = py::array_t<uint16_t, py::array::c_style>::ensure(raw_arr);
        if (!contiguous) {
            throw std::invalid_argument("Could not convert uint16 array to C-contiguous layout");
        }
        const py::buffer_info buf = contiguous.request();
        if (buf.ptr == nullptr || buf.size <= 0) {
            throw std::invalid_argument("Input uint16 array buffer is empty");
        }
        const int cv_type = (channels == 4) ? CV_16UC4 : (channels == 3 ? CV_16UC3 : CV_16UC1);
        return cv::Mat(static_cast<int>(rows), static_cast<int>(cols), cv_type, buf.ptr).clone();
    }
    if (kind == 'f') {
        const auto contiguous = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(raw_arr);
        if (!contiguous) {
            throw std::invalid_argument("Could not convert float array to contiguous float32");
        }
        const py::buffer_info buf = contiguous.request();
        if (buf.ptr == nullptr || buf.size <= 0) {
            throw std::invalid_argument("Input float array buffer is empty");
        }
        const int cv_type = (channels == 4) ? CV_32FC4 : (channels == 3 ? CV_32FC3 : CV_32FC1);
        return cv::Mat(static_cast<int>(rows), static_cast<int>(cols), cv_type, buf.ptr).clone();
    }

    throw std::invalid_argument("Unsupported NumPy dtype; expected uint8, uint16, or float");
}

}  // namespace

/**
 * @brief Unified ADAS Core Engine exposed to Python via pybind11.
 */
class AdasEngine {
private:
    mutable std::mutex engine_mutex_;
    VideoIngestor ingestor_;
    AnomalyCalculus anomaly_calc_;
    SHARPFaultTolerance sharp_;

public:
    explicit AdasEngine(
        size_t queue_capacity = 4,
        float mse_threshold = 0.08f,
        float gaussian_sigma = 1.5f,
        float target_latency_ms = 33.0f
    )
        : ingestor_(queue_capacity <= kMaxQueueCapacity ? queue_capacity
                    : throw std::invalid_argument("queue_capacity exceeds maximum (1024)")),
          anomaly_calc_(mse_threshold, gaussian_sigma),
          sharp_(target_latency_ms) {}

    ~AdasEngine() {
        if (Py_IsInitialized() && PyGILState_Check()) {
            py::gil_scoped_release release_gil;
            ingestor_.stop();
        } else {
            ingestor_.stop();
        }
    }

    bool startStream(const std::string& source) {
        py::gil_scoped_release release_gil;
        std::lock_guard<std::mutex> lock(engine_mutex_);
        if (ingestor_.isRunning()) {
            return true;
        }
        const bool configured = (source == "0" || source == "camera")
            ? ingestor_.openCamera(0)
            : ingestor_.openSource(source);
        if (!configured) {
            sharp_.setOffline(true);
            return false;
        }
        const bool started = ingestor_.start();
        sharp_.setOffline(!started);
        return started;
    }

    void stopStream() {
        py::gil_scoped_release release_gil;
        // Stop ingestor first so any blocked pop() wakes before engine_mutex_ is acquired.
        ingestor_.stop();
        std::lock_guard<std::mutex> lock(engine_mutex_);
        if (!ingestor_.isRunning()) {
            sharp_.setOffline(true);
        }
    }

    py::tuple processNextFrame(
        const py::object& recon_input = py::none(),
        bool include_visual = false,
        int timeout_ms = 20
    ) {
        const auto start_ts = std::chrono::steady_clock::now();
        const int clamped_timeout = std::clamp(timeout_ms, 0, kMaxPollTimeoutMs);

        const bool has_recon = !recon_input.is_none();
        cv::Mat recon_owned;
        if (has_recon) {
            recon_owned = numpyFloatToOwnedMat(recon_input);
        }

        cv::Mat raw;
        cv::Mat mse_heatmap;
        cv::Mat visual_heatmap;
        float mean_mse = 0.0f;
        bool has_frame = false;

        {
            py::gil_scoped_release release_gil;
            std::lock_guard<std::mutex> lock(engine_mutex_);

            has_frame = ingestor_.getNextFrame(raw, clamped_timeout);
            if (!has_frame) {
                if (ingestor_.hasFailed() || !ingestor_.isRunning()) {
                    sharp_.setOffline(true);
                }
            } else {
                const size_t capacity = ingestor_.getQueueCapacity();
                const float queue_fill = capacity > 0
                    ? static_cast<float>(ingestor_.getQueueSize()) / static_cast<float>(capacity)
                    : 1.0f;
                const uint64_t delivered = ingestor_.getTotalFramesIngested();
                const uint64_t dropped = ingestor_.getDroppedFrames();
                const uint64_t total_pushed = std::max(delivered, dropped);
                const float drop_rate = total_pushed > 0
                    ? static_cast<float>(dropped) / static_cast<float>(total_pushed)
                    : 0.0f;

                try {
                    if (has_recon) {
                        mean_mse = anomaly_calc_.computePixelwiseMSE(raw, recon_owned, mse_heatmap);
                        if (include_visual) {
                            anomaly_calc_.generateVisualHeatmap(mse_heatmap, visual_heatmap, true);
                        }
                    }
                    const auto end_ts = std::chrono::steady_clock::now();
                    const float latency_ms =
                        std::chrono::duration<float, std::milli>(end_ts - start_ts).count();
                    sharp_.setOffline(false);
                    sharp_.updateTelemetry(queue_fill, latency_ms, 0.0f, drop_rate);
                } catch (...) {
                    const auto end_ts = std::chrono::steady_clock::now();
                    const float latency_ms =
                        std::chrono::duration<float, std::milli>(end_ts - start_ts).count();
                    sharp_.setOffline(false);
                    sharp_.updateTelemetry(queue_fill, latency_ms, 1.0f, drop_rate);
                    throw;
                }
            }
        }

        if (!has_frame) {
            return py::make_tuple(false, py::none(), py::none(), py::none(), 0.0f);
        }

        py::array_t<uint8_t> raw_arr = matToNumpyZerocopyU8(raw);
        if (!has_recon) {
            // PRD raw-frame pass-through fallback: return raw frame without fabricated MSE.
            return py::make_tuple(true, raw_arr, py::none(), py::none(), 0.0f);
        }

        py::array_t<float> mse_arr = matToNumpyZerocopyF32(mse_heatmap);
        py::object visual_obj = include_visual
            ? py::object(matToNumpyZerocopyU8(visual_heatmap))
            : py::none();
        return py::make_tuple(true, raw_arr, mse_arr, visual_obj, mean_mse);
    }

    SystemHealthState getHealthState() const {
        return sharp_.getHealthState();
    }

    std::string getHealthStatus() const {
        return sharp_.getHealthStateString();
    }

    int getScaleFactor() const {
        return sharp_.getScaleFactor();
    }

    double getFPS() const {
        return ingestor_.getCurrentFPS();
    }

    size_t getQueueSize() const {
        return ingestor_.getQueueSize();
    }

    uint64_t getDroppedFrames() const {
        return ingestor_.getDroppedFrames();
    }

    std::string getLastError() const {
        return ingestor_.getLastError();
    }
};

PYBIND11_MODULE(adas_core, m) {
    m.doc() = "C++17 Zero-Copy Ingestion, Anomaly Calculus, and SHARP Fault-Tolerance Core";

    py::enum_<SystemHealthState>(m, "SystemHealthState")
        .value("NOMINAL", SystemHealthState::NOMINAL)
        .value("DEGRADED_ADAPTIVE", SystemHealthState::DEGRADED_ADAPTIVE)
        .value("SELF_HEALING", SystemHealthState::SELF_HEALING)
        .value("OFFLINE_RESILIENT", SystemHealthState::OFFLINE_RESILIENT);

    py::class_<AdasEngine>(m, "AdasEngine")
        .def(
            py::init<size_t, float, float, float>(),
            py::arg("queue_capacity") = 4,
            py::arg("mse_threshold") = 0.08f,
            py::arg("gaussian_sigma") = 1.5f,
            py::arg("target_latency_ms") = 33.0f
        )
        .def("start_stream", &AdasEngine::startStream, py::arg("source"))
        .def("stop_stream", &AdasEngine::stopStream)
        .def(
            "process_next_frame",
            &AdasEngine::processNextFrame,
            py::arg("recon_input") = py::none(),
            py::arg("include_visual") = false,
            py::arg("timeout_ms") = 20
        )
        .def("get_health_state", &AdasEngine::getHealthState)
        .def("get_health_status", &AdasEngine::getHealthStatus)
        .def("get_scale_factor", &AdasEngine::getScaleFactor)
        .def("get_fps", &AdasEngine::getFPS)
        .def("get_queue_size", &AdasEngine::getQueueSize)
        .def("get_dropped_frames", &AdasEngine::getDroppedFrames)
        .def("get_last_error", &AdasEngine::getLastError);

    py::class_<AnomalyCalculus>(m, "AnomalyCalculus")
        .def(
            py::init<float, float>(),
            py::arg("mse_threshold") = 0.08f,
            py::arg("gaussian_sigma") = 1.5f
        )
        .def("set_threshold", &AnomalyCalculus::setThreshold, py::arg("threshold"))
        .def("get_threshold", &AnomalyCalculus::getThreshold)
        .def(
            "compute_pixelwise_mse",
            [](const AnomalyCalculus& self, const py::object& raw_obj, const py::object& recon_obj) {
                const cv::Mat raw = numpyImageToOwnedMat(raw_obj);
                const cv::Mat recon = numpyImageToOwnedMat(recon_obj);
                cv::Mat heatmap;
                float mean_mse = 0.0f;
                {
                    py::gil_scoped_release release_gil;
                    mean_mse = self.computePixelwiseMSE(raw, recon, heatmap);
                }
                return py::make_tuple(mean_mse, matToNumpyZerocopyF32(heatmap));
            },
            py::arg("raw_frame"),
            py::arg("recon_frame")
        )
        .def(
            "generate_visual_heatmap",
            [](const AnomalyCalculus& self, const py::object& mse_obj, bool apply_colormap) {
                const cv::Mat mse = numpyFloatToOwnedMat(mse_obj);
                cv::Mat visual;
                {
                    py::gil_scoped_release release_gil;
                    self.generateVisualHeatmap(mse, visual, apply_colormap);
                }
                return matToNumpyZerocopyU8(visual);
            },
            py::arg("mse_matrix"),
            py::arg("apply_colormap") = false
        )
        .def(
            "compute_binary_anomaly_mask",
            [](const AnomalyCalculus& self, const py::object& mse_obj) {
                const cv::Mat mse = numpyFloatToOwnedMat(mse_obj);
                cv::Mat mask;
                {
                    py::gil_scoped_release release_gil;
                    self.computeBinaryAnomalyMask(mse, mask);
                }
                return matToNumpyZerocopyU8(mask);
            },
            py::arg("mse_matrix")
        )
        .def(
            "get_anomaly_stats",
            [](const AnomalyCalculus& self, const py::object& mse_obj) {
                const cv::Mat mse = numpyFloatToOwnedMat(mse_obj);
                float mean_mse = 0.0f;
                float max_mse = 0.0f;
                cv::Point max_loc(0, 0);
                {
                    py::gil_scoped_release release_gil;
                    self.getAnomalyStats(mse, mean_mse, max_mse, max_loc);
                }
                return py::make_tuple(mean_mse, max_mse, max_loc.x, max_loc.y);
            },
            py::arg("mse_matrix")
        );
}
