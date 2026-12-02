#include "video_ingestor.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <set>
#include <utility>

namespace {

bool validateAndCanonicalizeVideoPath(const std::string& source_path, std::string& canonical_out) {
    if (source_path.empty() || source_path.size() > 4096) {
        return false;
    }
    if (source_path.find('\0') != std::string::npos) {
        return false;
    }
    // Reject colon-prefixed protocols/schemes (allows only Windows drive letter C:\ or C:/).
    const size_t colon_pos = source_path.find(':');
    if (colon_pos != std::string::npos) {
        const bool is_win_drive =
            colon_pos == 1 &&
            std::isalpha(static_cast<unsigned char>(source_path[0])) &&
            source_path.size() > 2 &&
            (source_path[2] == '/' || source_path[2] == '\\');
        if (!is_win_drive) {
            return false;
        }
        if (source_path.find(':', 2) != std::string::npos) {
            return false;
        }
    }

    namespace fs = std::filesystem;
    const fs::path raw_path(source_path);
    for (const auto& part : raw_path) {
        if (part == "..") {
            return false;
        }
    }

    std::error_code ec;
    const fs::path canonical = fs::weakly_canonical(raw_path, ec);
    if (ec || !fs::exists(canonical, ec) || ec || !fs::is_regular_file(canonical, ec) || ec) {
        return false;
    }

    std::string ext = canonical.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    static const std::set<std::string> kAllowedVideoExts = {
        ".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v", ".mpg", ".mpeg", ".ts"
    };
    if (kAllowedVideoExts.find(ext) == kAllowedVideoExts.end()) {
        return false;
    }

    canonical_out = canonical.string();
    return canonical_out.size() <= 4096;
}

}  // namespace

VideoIngestor::VideoIngestor(size_t queue_capacity)
    : frame_queue_(queue_capacity) {}

VideoIngestor::~VideoIngestor() {
    stop();
}

bool VideoIngestor::openSource(const std::string& source_path) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (is_running_.load(std::memory_order_acquire)) {
        setLastError("Cannot reconfigure source while ingestor is running");
        return false;
    }
    std::string canonical_path;
    if (!validateAndCanonicalizeVideoPath(source_path, canonical_path)) {
        setLastError("Invalid or disallowed video source path");
        return false;
    }
    source_path_ = std::move(canonical_path);
    is_camera_ = false;
    has_source_ = true;
    setLastError("");
    return true;
}

bool VideoIngestor::openCamera(int camera_index) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (is_running_.load(std::memory_order_acquire)) {
        setLastError("Cannot reconfigure camera while ingestor is running");
        return false;
    }
    if (camera_index < 0 || camera_index > kMaxCameraIndex) {
        setLastError("Camera index out of supported range [0, 64]");
        return false;
    }
    camera_index_ = camera_index;
    is_camera_ = true;
    has_source_ = true;
    setLastError("");
    return true;
}

bool VideoIngestor::start() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (is_running_.load(std::memory_order_acquire)) {
        return true;
    }
    if (ingestion_thread_.joinable()) {
        ingestion_thread_.join();
    }
    if (!has_source_) {
        setLastError("No video source or camera configured");
        has_failed_.store(true, std::memory_order_release);
        return false;
    }

    frame_queue_.reset();
    has_failed_.store(false, std::memory_order_release);
    total_frames_ingested_.store(0, std::memory_order_relaxed);
    current_fps_.store(0.0, std::memory_order_relaxed);

    cv::VideoCapture cap;
    const bool opened = is_camera_
        ? cap.open(camera_index_, cv::CAP_ANY)
        : cap.open(source_path_, cv::CAP_FFMPEG);

    if (!opened || !cap.isOpened()) {
        setLastError(is_camera_
            ? ("Failed to open camera index " + std::to_string(camera_index_))
            : "Failed to open configured video source");
        has_failed_.store(true, std::memory_order_release);
        return false;
    }

    const double prop_w = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    const double prop_h = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    const bool bad_dims =
        !std::isfinite(prop_w) || !std::isfinite(prop_h) ||
        prop_w < 0.0 || prop_h < 0.0 ||
        prop_w > kMaxFrameDimension || prop_h > kMaxFrameDimension ||
        (!is_camera_ && (prop_w <= 0.0 || prop_h <= 0.0));
    if (bad_dims) {
        cap.release();
        setLastError("Reported stream dimensions invalid or exceed supported bounds");
        has_failed_.store(true, std::memory_order_release);
        return false;
    }

    const bool loop_file = !is_camera_;
    setLastError("");
    is_running_.store(true, std::memory_order_release);
    try {
        ingestion_thread_ = std::thread(&VideoIngestor::ingestionLoop, this, std::move(cap), loop_file);
    } catch (...) {
        is_running_.store(false, std::memory_order_release);
        setLastError("Failed to spawn ingestion thread");
        has_failed_.store(true, std::memory_order_release);
        return false;
    }
    return true;
}

void VideoIngestor::stop() {
    // Hold lifecycle_mutex_ across join() so start()/open*() cannot race with shutdown.
    // ingestionLoop() only locks error_mutex_ and frame_queue_.mutex_, preventing deadlock.
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    is_running_.store(false, std::memory_order_release);
    frame_queue_.stop();
    if (ingestion_thread_.joinable()) {
        ingestion_thread_.join();
    }
}

void VideoIngestor::ingestionLoop(cv::VideoCapture cap, bool loop_file) {
    auto last_time = std::chrono::steady_clock::now();
    int frame_counter = 0;
    int consecutive_failures = 0;

    while (is_running_.load(std::memory_order_acquire)) {
        cv::Mat frame;
        const bool read_success = cap.read(frame);
        if (!read_success || frame.empty()) {
            ++consecutive_failures;
            if (loop_file && cap.set(cv::CAP_PROP_POS_FRAMES, 0)) {
                if (consecutive_failures < kMaxConsecutiveFailures) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    continue;
                }
            }
            if (consecutive_failures >= kMaxConsecutiveFailures) {
                setLastError("Exceeded consecutive video frame read failures");
                has_failed_.store(true, std::memory_order_release);
                is_running_.store(false, std::memory_order_release);
                frame_queue_.stop();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        if (frame.dims != 2 || frame.depth() != CV_8U ||
            (frame.channels() != 1 && frame.channels() != 3 && frame.channels() != 4) ||
            frame.cols <= 0 || frame.rows <= 0 ||
            frame.cols > kMaxFrameDimension || frame.rows > kMaxFrameDimension) {
            setLastError("Frame format or dimensions violate safety bounds");
            has_failed_.store(true, std::memory_order_release);
            is_running_.store(false, std::memory_order_release);
            frame_queue_.stop();
            break;
        }

        consecutive_failures = 0;

        if (!frame_queue_.push(std::move(frame))) {
            break;
        }

        total_frames_ingested_.fetch_add(1, std::memory_order_relaxed);
        ++frame_counter;

        const auto current_time = std::chrono::steady_clock::now();
        const double elapsed_sec = std::chrono::duration<double>(current_time - last_time).count();
        if (elapsed_sec >= 1.0) {
            current_fps_.store(static_cast<double>(frame_counter) / elapsed_sec,
                               std::memory_order_relaxed);
            frame_counter = 0;
            last_time = current_time;
        }
    }

    cap.release();
}

bool VideoIngestor::getNextFrame(cv::Mat& frame, int timeout_ms) {
    return frame_queue_.pop(frame, timeout_ms);
}
