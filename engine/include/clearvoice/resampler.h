#pragma once

#include "clearvoice/dsp_engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace clearvoice {

// Allocation-free streaming 4-point Hermite cubic resampler supporting
// arbitrary sample-rate conversion and PI clock-drift ratio adjustments.
class AdaptiveResampler final {
public:
    AdaptiveResampler() = default;

    void reset() noexcept {
        history_.fill(StereoFrame{});
        phase_ = 0.0;
        primed_ = false;
    }

    // Resamples input frames into output[0..max_output_frames) at step = (src_rate / dst_rate) * drift_ratio.
    // Returns {consumed_input_frames, produced_output_frames}.
    struct Result {
        std::size_t consumed{};
        std::size_t produced{};
    };

    Result process(const StereoFrame* input,
                   std::size_t input_frames,
                   StereoFrame* output,
                   std::size_t max_output_frames,
                   double step_ratio) noexcept {
        if (input == nullptr || output == nullptr || input_frames == 0 || max_output_frames == 0) {
            return {0, 0};
        }
        const double step = std::clamp(step_ratio, 0.25, 4.0);
        std::size_t in_idx = 0;
        std::size_t out_idx = 0;

        if (!primed_) {
            history_[0] = input[0];
            history_[1] = input[0];
            history_[2] = input[0];
            history_[3] = input[0];
            primed_ = true;
        }

        while (out_idx < max_output_frames) {
            while (phase_ >= 1.0) {
                if (in_idx >= input_frames) {
                    return {in_idx, out_idx};
                }
                history_[0] = history_[1];
                history_[1] = history_[2];
                history_[2] = history_[3];
                history_[3] = input[in_idx++];
                phase_ -= 1.0;
            }

            const float t = static_cast<float>(phase_);
            output[out_idx++] = {
                hermite(history_[0].left, history_[1].left, history_[2].left, history_[3].left, t),
                hermite(history_[0].right, history_[1].right, history_[2].right, history_[3].right, t),
            };
            phase_ += step;
        }

        return {in_idx, out_idx};
    }

private:
    [[nodiscard]] static float hermite(float xm1, float x0, float x1, float x2, float t) noexcept {
        const float c0 = x0;
        const float c1 = 0.5F * (x1 - xm1);
        const float c2 = xm1 - 2.5F * x0 + 2.0F * x1 - 0.5F * x2;
        const float c3 = 0.5F * (x2 - xm1) + 1.5F * (x0 - x1);
        return ((c3 * t + c2) * t + c1) * t + c0;
    }

    std::array<StereoFrame, 4> history_{};
    double phase_{0.0};
    bool primed_{false};
};

}  // namespace clearvoice
