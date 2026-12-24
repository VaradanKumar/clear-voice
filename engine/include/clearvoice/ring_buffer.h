#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <vector>

namespace clearvoice {

class PiDriftController {
public:
    PiDriftController(float target_fill, float proportional, float integral) noexcept
        : target_fill_(target_fill), proportional_(proportional), integral_(integral) {}

    [[nodiscard]] float update(std::size_t measured_fill) noexcept {
        const float error = static_cast<float>(measured_fill) - target_fill_;
        integral_error_ = std::clamp(integral_error_ + error, -target_fill_, target_fill_);
        const float ratio_delta = proportional_ * error + integral_ * integral_error_;
        return std::clamp(1.0F + ratio_delta / target_fill_, 0.9990F, 1.0010F);
    }

private:
    float target_fill_{};
    float proportional_{};
    float integral_{};
    float integral_error_{};
};

template <class T>
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(std::size_t capacity = 0) : buffer_(capacity) {}

    [[nodiscard]] std::size_t capacity() const noexcept { return buffer_.size(); }

    [[nodiscard]] std::size_t readable() const noexcept {
        return count_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::size_t writable() const noexcept {
        if (buffer_.empty()) return 0;
        return buffer_.size() - readable();
    }

    void clear() noexcept {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
        count_.store(0, std::memory_order_release);
    }

    bool push(const T* values, std::size_t count) noexcept {
        if (count == 0) return true;
        if (count > writable()) return false;
        std::size_t head = head_.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < count; ++i) {
            buffer_[head] = values[i];
            head = (head + 1) % buffer_.size();
        }
        head_.store(head, std::memory_order_release);
        count_.fetch_add(count, std::memory_order_release);
        return true;
    }

    bool pop(T* values, std::size_t count) noexcept {
        if (count == 0) return true;
        if (count > readable()) return false;
        std::size_t tail = tail_.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = buffer_[tail];
            tail = (tail + 1) % buffer_.size();
        }
        tail_.store(tail, std::memory_order_release);
        count_.fetch_sub(count, std::memory_order_release);
        return true;
    }

private:
    std::vector<T> buffer_;
    std::atomic<std::size_t> head_{0};
    std::atomic<std::size_t> tail_{0};
    std::atomic<std::size_t> count_{0};
};

}  // namespace clearvoice
