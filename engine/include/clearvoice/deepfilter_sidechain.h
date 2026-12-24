#pragma once

#include "clearvoice/dsp_engine.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace clearvoice {

// Optional runtime-loaded DeepFilterNet3 speech-confidence sidechain.
// Never required at link time; if deepfilter.dll or the model archive is
// unavailable, is_available() returns false and callers fall back to DSP-only.
class DeepFilterSidechain final {
public:
    DeepFilterSidechain(const std::string& dll_path, const std::string& model_tar_gz_path);
    ~DeepFilterSidechain();

    DeepFilterSidechain(const DeepFilterSidechain&) = delete;
    DeepFilterSidechain& operator=(const DeepFilterSidechain&) = delete;
    DeepFilterSidechain(DeepFilterSidechain&&) noexcept;
    DeepFilterSidechain& operator=(DeepFilterSidechain&&) noexcept;

    [[nodiscard]] bool is_available() const noexcept;
    [[nodiscard]] std::size_t hop_size() const noexcept;

    // Computes per-frame dialogue confidence in [0, 1] for 48 kHz stereo input.
    // Returns false if unavailable (leaving confidence_out empty for DSP fallback).
    bool compute_confidence(std::span<const StereoFrame> input,
                            std::vector<float>& confidence_out);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace clearvoice
