#include "clearvoice/deepfilter_sidechain.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace clearvoice {

class DeepFilterSidechain::Impl {
public:
    using DfCreateFn = void* (*)(const char* path, float atten_lim, const char* log_level);
    using DfGetFrameLenFn = std::size_t (*)(void* st);
    using DfProcessFrameFn = float (*)(void* st, float* input, float* output);
    using DfFreeFn = void (*)(void* st);

    Impl(const std::string& dll_path, const std::string& model_tar_gz_path) {
#ifdef _WIN32
        if (dll_path.empty() || model_tar_gz_path.empty()) {
            return;
        }
        module_ = LoadLibraryA(dll_path.c_str());
        if (!module_) {
            return;
        }
        df_create_ = reinterpret_cast<DfCreateFn>(GetProcAddress(module_, "df_create"));
        df_get_frame_len_ = reinterpret_cast<DfGetFrameLenFn>(GetProcAddress(module_, "df_get_frame_length"));
        df_process_frame_ = reinterpret_cast<DfProcessFrameFn>(GetProcAddress(module_, "df_process_frame"));
        df_free_ = reinterpret_cast<DfFreeFn>(GetProcAddress(module_, "df_free"));

        if (!df_create_ || !df_get_frame_len_ || !df_process_frame_ || !df_free_) {
            cleanup();
            return;
        }
        state_ = df_create_(model_tar_gz_path.c_str(), 100.0F, nullptr);
        if (!state_) {
            cleanup();
            return;
        }
        hop_ = df_get_frame_len_(state_);
        if (hop_ == 0) {
            cleanup();
            return;
        }
        in_frame_.resize(hop_, 0.0F);
        out_frame_.resize(hop_, 0.0F);
#else
        (void)dll_path;
        (void)model_tar_gz_path;
#endif
    }

    ~Impl() { cleanup(); }

    void cleanup() noexcept {
#ifdef _WIN32
        if (state_ && df_free_) {
            df_free_(state_);
            state_ = nullptr;
        }
        if (module_) {
            FreeLibrary(module_);
            module_ = nullptr;
        }
#endif
        hop_ = 0;
    }

    [[nodiscard]] bool available() const noexcept { return state_ != nullptr && hop_ > 0; }
    [[nodiscard]] std::size_t hop_size() const noexcept { return hop_; }

    bool compute_confidence(std::span<const StereoFrame> input,
                            std::vector<float>& confidence_out) {
        if (!available() || input.empty()) {
            confidence_out.clear();
            return false;
        }
        confidence_out.resize(input.size());
        std::size_t offset = 0;
        while (offset < input.size()) {
            const std::size_t count = std::min(hop_, input.size() - offset);
            for (std::size_t i = 0; i < count; ++i) {
                in_frame_[i] = 0.5F * (input[offset + i].left + input[offset + i].right);
            }
            for (std::size_t i = count; i < hop_; ++i) {
                in_frame_[i] = 0.0F;
            }
            const float lsnr = df_process_frame_(state_, in_frame_.data(), out_frame_.data());
            const float conf = std::clamp(1.0F / (1.0F + std::exp(-(lsnr + 1.0F) / 4.5F)), 0.0F, 1.0F);
            for (std::size_t i = 0; i < count; ++i) {
                confidence_out[offset + i] = conf;
            }
            offset += count;
        }
        return true;
    }

private:
#ifdef _WIN32
    HMODULE module_{nullptr};
#endif
    DfCreateFn df_create_{nullptr};
    DfGetFrameLenFn df_get_frame_len_{nullptr};
    DfProcessFrameFn df_process_frame_{nullptr};
    DfFreeFn df_free_{nullptr};
    void* state_{nullptr};
    std::size_t hop_{0};
    std::vector<float> in_frame_;
    std::vector<float> out_frame_;
};

DeepFilterSidechain::DeepFilterSidechain(const std::string& dll_path, const std::string& model_tar_gz_path)
    : impl_(std::make_unique<Impl>(dll_path, model_tar_gz_path)) {}

DeepFilterSidechain::~DeepFilterSidechain() = default;
DeepFilterSidechain::DeepFilterSidechain(DeepFilterSidechain&&) noexcept = default;
DeepFilterSidechain& DeepFilterSidechain::operator=(DeepFilterSidechain&&) noexcept = default;

bool DeepFilterSidechain::is_available() const noexcept { return impl_->available(); }
std::size_t DeepFilterSidechain::hop_size() const noexcept { return impl_->hop_size(); }

bool DeepFilterSidechain::compute_confidence(std::span<const StereoFrame> input,
                                             std::vector<float>& confidence_out) {
    return impl_->compute_confidence(input, confidence_out);
}

}  // namespace clearvoice
