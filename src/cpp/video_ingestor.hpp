#ifndef VIDEO_INGESTOR_HPP
#define VIDEO_INGESTOR_HPP

#include "frame_queue.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>

/**
 * @brief Multithreaded Video Ingestion Backend in C++.
 * Captures camera or video streams asynchronously into a bounded queue.
 */
class VideoIngestor {
private:
    static constexpr int kMaxFrameDimension = 8192;
    static constexpr int kMaxCameraIndex = 64;
    static constexpr size_t kMaxSourceLength = 4096;
    static constexpr int kMaxConsecutiveFailures = 30;

    mutable std::mutex lifecycle_mutex_;
    mutable std::mutex error_mutex_;
    std::string source_path_;
    int camera_index_{0};
    bool is_camera_{false};
    bool has_source_{false};

    std::atomic<bool> is_running_{false};
    std::atomic<bool> has_failed_{false};
    std::string last_error_;
    std::thread ingestion_thread_;

    IsolatedMemoryQueue<cv::Mat> frame_queue_;

    std::atomic<uint64_t> total_frames_ingested_{0};
    std::atomic<double> current_fps_{0.0};

    void setLastError(const std::string& msg) {
        std::lock_guard<std::mutex> lock(error_mutex_);
        last_error_ = msg;
    }
    void ingestionLoop(cv::VideoCapture cap, bool loop_file);

public:
    explicit VideoIngestor(size_t queue_capacity = 4);
    ~VideoIngestor();

    VideoIngestor(const VideoIngestor&) = delete;
    VideoIngestor& operator=(const VideoIngestor&) = delete;
    VideoIngestor(VideoIngestor&&) = delete;
    VideoIngestor& operator=(VideoIngestor&&) = delete;

    bool openSource(const std::string& source_path);
    bool openCamera(int camera_index = 0);

    bool start();
    void stop();

    bool getNextFrame(cv::Mat& frame, int timeout_ms = 50);

    size_t getQueueSize() const { return frame_queue_.size(); }
    size_t getQueueCapacity() const { return frame_queue_.capacity(); }
    uint64_t getTotalFramesIngested() const { return total_frames_ingested_.load(std::memory_order_relaxed); }
    uint64_t getDroppedFrames() const { return frame_queue_.dropped_count(); }
    double getCurrentFPS() const { return current_fps_.load(std::memory_order_relaxed); }
    bool isRunning() const { return is_running_.load(std::memory_order_acquire); }
    bool hasFailed() const { return has_failed_.load(std::memory_order_acquire); }

    std::string getLastError() const {
        std::lock_guard<std::mutex> lock(error_mutex_);
        return last_error_;
    }
};

#endif // VIDEO_INGESTOR_HPP
