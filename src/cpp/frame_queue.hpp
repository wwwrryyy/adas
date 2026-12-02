#ifndef FRAME_QUEUE_HPP
#define FRAME_QUEUE_HPP

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <stdexcept>
#include <utility>

/**
 * @brief Thread-safe bounded queue with oldest-frame eviction under backpressure.
 */
template <typename T>
class IsolatedMemoryQueue {
private:
    std::queue<T> queue_;
    mutable std::mutex mutex_;
    std::condition_variable cv_push_;
    std::condition_variable cv_pop_;
    size_t capacity_;
    bool stopped_{false};
    std::atomic<uint64_t> dropped_count_{0};

    template <typename U>
    bool pushImpl(U&& item, int timeout_ms) {
        const int clamped_ms = timeout_ms < 0 ? 0 : timeout_ms;
        T evicted{};
        bool has_evicted = false;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (!cv_push_.wait_for(lock, std::chrono::milliseconds(clamped_ms),
                                   [this] { return queue_.size() < capacity_ || stopped_; })) {
                if (stopped_) {
                    return false;
                }
                if (!queue_.empty()) {
                    evicted = std::move(queue_.front());
                    queue_.pop();
                    has_evicted = true;
                    dropped_count_.fetch_add(1, std::memory_order_relaxed);
                }
            }

            if (stopped_) {
                return false;
            }

            queue_.push(std::forward<U>(item));
        }

        // Destroy evicted item after releasing mutex_ (e.g., cv::fastFree).
        (void)has_evicted;
        cv_pop_.notify_one();
        return true;
    }

public:
    explicit IsolatedMemoryQueue(size_t capacity = 4) : capacity_(capacity) {
        if (capacity_ == 0) {
            throw std::invalid_argument("IsolatedMemoryQueue capacity must be >= 1");
        }
    }

    IsolatedMemoryQueue(const IsolatedMemoryQueue&) = delete;
    IsolatedMemoryQueue& operator=(const IsolatedMemoryQueue&) = delete;
    IsolatedMemoryQueue(IsolatedMemoryQueue&&) = delete;
    IsolatedMemoryQueue& operator=(IsolatedMemoryQueue&&) = delete;

    bool push(const T& item, int timeout_ms = 10) {
        return pushImpl(item, timeout_ms);
    }

    bool push(T&& item, int timeout_ms = 10) {
        return pushImpl(std::move(item), timeout_ms);
    }

    bool pop(T& item, int timeout_ms = 50) {
        const int clamped_ms = timeout_ms < 0 ? 0 : timeout_ms;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (!cv_pop_.wait_for(lock, std::chrono::milliseconds(clamped_ms),
                                  [this] { return !queue_.empty() || stopped_; })) {
                return false;
            }

            if (stopped_ && queue_.empty()) {
                return false;
            }

            item = std::move(queue_.front());
            queue_.pop();
        }
        cv_push_.notify_one();
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    size_t capacity() const {
        return capacity_;
    }

    uint64_t dropped_count() const {
        return dropped_count_.load(std::memory_order_relaxed);
    }

    bool is_stopped() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stopped_;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        cv_push_.notify_all();
        cv_pop_.notify_all();
    }

    void reset() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            std::queue<T> empty;
            std::swap(queue_, empty);
            stopped_ = false;
            dropped_count_.store(0, std::memory_order_relaxed);
        }
        cv_push_.notify_all();
    }

    void clear() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            std::queue<T> empty;
            std::swap(queue_, empty);
        }
        cv_push_.notify_all();
    }
};

#endif // FRAME_QUEUE_HPP
