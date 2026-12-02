#ifndef SHARP_FAULT_TOLERANCE_HPP
#define SHARP_FAULT_TOLERANCE_HPP

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>

/**
 * @brief Self-Healing Approximate Resilient Programming (SHARP) Paradigm.
 * Maintains fault-tolerant edge inference under frame drops, atmospheric noise,
 * offline stream interruption, or hardware thermal throttling.
 */
enum class SystemHealthState {
    NOMINAL,
    DEGRADED_ADAPTIVE,
    SELF_HEALING,
    OFFLINE_RESILIENT
};

struct TelemetrySnapshot {
    SystemHealthState health_state;
    int scale_factor;
    std::string health_status;
    float queue_pressure;
    float frame_drop_rate;
    float current_latency_ms;
    float target_latency_ms;
};

class SHARPFaultTolerance {
private:
    mutable std::mutex mutex_;
    SystemHealthState current_health_{SystemHealthState::NOMINAL};
    float queue_pressure_{0.0f};
    float frame_drop_rate_{0.0f};
    float current_latency_ms_{0.0f};
    float target_latency_ms_{33.0f};
    bool offline_{false};

    static std::string formatHealthState(SystemHealthState state) {
        switch (state) {
            case SystemHealthState::NOMINAL:
                return "NOMINAL (100% Edge Efficiency)";
            case SystemHealthState::DEGRADED_ADAPTIVE:
                return "ADAPTIVE (Noise Suppression Active)";
            case SystemHealthState::SELF_HEALING:
                return "SELF-HEALING (Dynamic Resolution Recovery)";
            case SystemHealthState::OFFLINE_RESILIENT:
                return "OFFLINE RESILIENT (Local Metadata Buffer)";
        }
        return "UNKNOWN";
    }

public:
    explicit SHARPFaultTolerance(float target_latency_ms = 33.0f)
        : target_latency_ms_(target_latency_ms) {
        if (!std::isfinite(target_latency_ms_) || target_latency_ms_ <= 0.0f) {
            throw std::invalid_argument("target_latency_ms must be finite and positive");
        }
    }

    void updateTelemetry(
        float queue_fill_ratio,
        float latency_ms,
        float noise_level,
        float frame_drop_rate = 0.0f
    ) {
        std::lock_guard<std::mutex> lock(mutex_);

        if (offline_) {
            current_health_ = SystemHealthState::OFFLINE_RESILIENT;
            return;
        }

        const bool valid_inputs =
            std::isfinite(queue_fill_ratio) && queue_fill_ratio >= 0.0f &&
            std::isfinite(latency_ms) && latency_ms >= 0.0f &&
            std::isfinite(noise_level) && noise_level >= 0.0f &&
            std::isfinite(frame_drop_rate) && frame_drop_rate >= 0.0f;

        if (!valid_inputs) {
            // Fail-safe: preserve SELF_HEALING if already active, else degrade.
            if (current_health_ != SystemHealthState::SELF_HEALING) {
                current_health_ = SystemHealthState::DEGRADED_ADAPTIVE;
            }
            return;
        }

        queue_pressure_ = queue_fill_ratio;
        current_latency_ms_ = latency_ms;
        frame_drop_rate_ = frame_drop_rate;

        if (queue_fill_ratio > 0.85f || latency_ms > 50.0f || frame_drop_rate > 0.20f) {
            current_health_ = SystemHealthState::SELF_HEALING;
        } else if (
            queue_fill_ratio > 0.60f ||
            latency_ms > target_latency_ms_ ||
            noise_level > 0.15f ||
            frame_drop_rate > 0.05f
        ) {
            current_health_ = SystemHealthState::DEGRADED_ADAPTIVE;
        } else {
            current_health_ = SystemHealthState::NOMINAL;
        }
    }

    void setOffline(bool offline) {
        std::lock_guard<std::mutex> lock(mutex_);
        offline_ = offline;
        if (offline_) {
            current_health_ = SystemHealthState::OFFLINE_RESILIENT;
        } else if (current_health_ == SystemHealthState::OFFLINE_RESILIENT) {
            current_health_ = SystemHealthState::NOMINAL;
        }
    }

    TelemetrySnapshot getSnapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return TelemetrySnapshot{
            current_health_,
            current_health_ == SystemHealthState::SELF_HEALING ? 2 : 1,
            formatHealthState(current_health_),
            queue_pressure_,
            frame_drop_rate_,
            current_latency_ms_,
            target_latency_ms_,
        };
    }

    std::string getHealthStateString() const {
        return formatHealthState(getHealthState());
    }

    int getScaleFactor() const {
        return getHealthState() == SystemHealthState::SELF_HEALING ? 2 : 1;
    }

    SystemHealthState getHealthState() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_health_;
    }

    float getQueuePressure() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_pressure_;
    }

    float getFrameDropRate() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return frame_drop_rate_;
    }

    float getCurrentLatencyMs() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_latency_ms_;
    }

    float getTargetLatencyMs() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return target_latency_ms_;
    }
};

#endif // SHARP_FAULT_TOLERANCE_HPP
