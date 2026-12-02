#include "frame_queue.hpp"
#include "sharp_fault_tolerance.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_checks_passed{0};

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] Line " << line << ": " << expr << '\n';
        std::exit(1);
    }
    ++g_checks_passed;
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void testQueueZeroCapacityThrows() {
    bool threw = false;
    try {
        IsolatedMemoryQueue<int> q(0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void testQueueFifoAndBounds() {
    IsolatedMemoryQueue<int> q(3);
    CHECK(q.capacity() == 3);
    CHECK(q.size() == 0);
    CHECK(q.dropped_count() == 0);

    CHECK(q.push(10, 5));
    CHECK(q.push(20, 5));
    CHECK(q.push(30, 5));
    CHECK(q.size() == 3);

    // Full queue: oldest (10) evicted on timeout, size stays <= capacity
    CHECK(q.push(40, 5));
    CHECK(q.size() == 3);
    CHECK(q.dropped_count() == 1);

    int val = 0;
    CHECK(q.pop(val, 5) && val == 20);
    CHECK(q.pop(val, 5) && val == 30);
    CHECK(q.pop(val, 5) && val == 40);
    CHECK(q.size() == 0);
    CHECK(!q.pop(val, 2));
}

void testQueueMoveOnlyAndNegativeTimeout() {
    IsolatedMemoryQueue<std::unique_ptr<int>> q(2);
    CHECK(q.push(std::make_unique<int>(42), -10));
    std::unique_ptr<int> out;
    CHECK(q.pop(out, -5));
    CHECK(out != nullptr && *out == 42);
}

void testQueueStopDrainResetAndClear() {
    IsolatedMemoryQueue<int> q(2);
    CHECK(q.push(1, 5));
    CHECK(q.push(2, 5));

    q.stop();
    CHECK(q.is_stopped());
    CHECK(!q.push(3, 5));
    CHECK(q.dropped_count() == 0);

    // Drain remaining items after stop()
    int val = 0;
    CHECK(q.pop(val, 5) && val == 1);
    CHECK(q.pop(val, 5) && val == 2);
    CHECK(!q.pop(val, 5));

    // Restartable after reset()
    q.reset();
    CHECK(!q.is_stopped());
    CHECK(q.push(99, 5));
    CHECK(q.pop(val, 5) && val == 99);

    // clear() wakes waiting producer
    CHECK(q.push(1, 5));
    CHECK(q.push(2, 5));
    std::atomic<bool> pushed{false};
    std::thread producer([&]() {
        pushed = q.push(3, 500);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    q.clear();
    producer.join();
    CHECK(pushed.load());
    CHECK(q.pop(val, 5) && val == 3);
}

void testQueueStopWakeupStress() {
    for (int iter = 0; iter < 25; ++iter) {
        IsolatedMemoryQueue<int> q(4);
        std::atomic<bool> consumer_exited{false};
        std::thread consumer([&]() {
            int x = 0;
            while (q.pop(x, 200)) {}
            consumer_exited = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        q.stop();
        consumer.join();
        CHECK(consumer_exited.load());
    }
}

void testSharpFaultToleranceStatesAndSafety() {
    SHARPFaultTolerance sharp(33.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::NOMINAL);
    CHECK(sharp.getScaleFactor() == 1);
    CHECK(sharp.getTargetLatencyMs() == 33.0f);

    // Nominal bounds
    sharp.updateTelemetry(0.3f, 20.0f, 0.05f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::NOMINAL);
    CHECK(sharp.getScaleFactor() == 1);

    // Exceeding target_latency_ms_ (33ms) -> DEGRADED_ADAPTIVE
    sharp.updateTelemetry(0.3f, 34.0f, 0.05f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::DEGRADED_ADAPTIVE);
    CHECK(sharp.getScaleFactor() == 1);

    // High queue/latency -> SELF_HEALING (scale_factor == 2)
    sharp.updateTelemetry(0.90f, 55.0f, 0.05f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::SELF_HEALING);
    CHECK(sharp.getScaleFactor() == 2);

    // Non-finite telemetry must preserve SELF_HEALING (not downgrade)
    sharp.updateTelemetry(std::numeric_limits<float>::quiet_NaN(), 10.0f, 0.0f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::SELF_HEALING);
    CHECK(sharp.getScaleFactor() == 2);

    // Return to nominal, then verify non-finite/negative never fails open to NOMINAL
    sharp.updateTelemetry(0.1f, 10.0f, 0.0f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::NOMINAL);
    sharp.updateTelemetry(std::numeric_limits<float>::quiet_NaN(), 10.0f, 0.0f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::DEGRADED_ADAPTIVE);
    sharp.updateTelemetry(0.1f, std::numeric_limits<float>::infinity(), 0.0f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::DEGRADED_ADAPTIVE);
    sharp.updateTelemetry(-0.5f, 10.0f, 0.0f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::DEGRADED_ADAPTIVE);

    // Offline state reachable and sticky until cleared
    sharp.setOffline(true);
    CHECK(sharp.getHealthState() == SystemHealthState::OFFLINE_RESILIENT);
    sharp.updateTelemetry(0.1f, 10.0f, 0.0f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::OFFLINE_RESILIENT);
    sharp.setOffline(false);
    sharp.updateTelemetry(0.1f, 10.0f, 0.0f, 0.0f);
    CHECK(sharp.getHealthState() == SystemHealthState::NOMINAL);
}

void testSharpConcurrencyStress() {
    SHARPFaultTolerance sharp(33.0f);
    std::atomic<bool> done{false};

    std::thread writer([&]() {
        for (int i = 0; i < 5000; ++i) {
            float lat = (i % 3 == 0) ? 60.0f : ((i % 2 == 0) ? 35.0f : 15.0f);
            sharp.updateTelemetry(0.2f + 0.7f * (i % 2), lat, 0.05f, 0.01f);
        }
        done = true;
    });

    std::thread reader([&]() {
        while (!done.load()) {
            const auto snap = sharp.getSnapshot();
            CHECK(!snap.health_status.empty());
            if (snap.health_state == SystemHealthState::SELF_HEALING) {
                CHECK(snap.scale_factor == 2);
            } else {
                CHECK(snap.scale_factor == 1);
            }
        }
    });

    writer.join();
    reader.join();
}

}  // namespace

int main() {
    testQueueZeroCapacityThrows();
    testQueueFifoAndBounds();
    testQueueMoveOnlyAndNegativeTimeout();
    testQueueStopDrainResetAndClear();
    testQueueStopWakeupStress();
    testSharpFaultToleranceStatesAndSafety();
    testSharpConcurrencyStress();
    std::cout << "[+] C++ core checks passed: " << g_checks_passed.load() << '\n';
    return 0;
}
