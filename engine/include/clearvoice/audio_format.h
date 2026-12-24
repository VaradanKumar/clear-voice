#pragma once

#include "clearvoice/dsp_engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace clearvoice {

template <typename Sample>
[[nodiscard]] Sample encode_audio_sample(float sample) noexcept {
    const float bounded = std::clamp(sample, -1.0F, 1.0F);
    if constexpr (std::is_same_v<Sample, float>) {
        return bounded;
    } else if constexpr (std::is_same_v<Sample, std::int16_t>) {
        return static_cast<std::int16_t>(bounded * 32767.0F);
    } else if constexpr (std::is_same_v<Sample, std::int32_t>) {
        return static_cast<std::int32_t>(bounded * 2147483647.0F);
    } else {
        static_assert(std::is_same_v<Sample, float> ||
                      std::is_same_v<Sample, std::int16_t> ||
                      std::is_same_v<Sample, std::int32_t>,
                      "Unsupported WASAPI sample type");
    }
}

template <typename Sample>
void write_stereo_interleaved(std::span<const StereoFrame> input,
                              std::span<Sample> output,
                              std::size_t channels) {
    if (channels == 0 || output.size() != input.size() * channels) {
        throw std::invalid_argument("Output span must match frame count and channel count");
    }

    for (std::size_t frame = 0; frame < input.size(); ++frame) {
        Sample* output_frame = output.data() + frame * channels;
        std::fill_n(output_frame, channels, Sample{});
        output_frame[0] = encode_audio_sample<Sample>(input[frame].left);
        if (channels > 1) {
            output_frame[1] = encode_audio_sample<Sample>(input[frame].right);
        }
    }
}

}  // namespace clearvoice
