#pragma once

#include <cstddef>
#include <memory>
#include <span>

namespace clearvoice {

struct StereoFrame {
    float left{};
    float right{};
};

enum class ListeningMode {
    SmartBalance,
    DialogueBoost,
    Cinema,
    Night,
    VolumeLeveler,
};

struct CompressorSettings {
    float threshold_db{};
    float ratio{};
    float knee_db{};
    float attack_ms{};
    float release_ms{};
};

struct ModeSettings {
    CompressorSettings low_band{};
    CompressorSettings mid_band{};
    CompressorSettings high_band{};
    float dialogue_highpass_hz{85.0F};
    float dialogue_presence_hz{3000.0F};
    float dialogue_presence_db{2.8F};
    float dialogue_makeup_db{1.8F};
    float music_duck_max_db{5.5F};
    float effects_duck_max_db{6.5F};
    float duck_attack_ms{18.0F};
    float duck_hold_ms{180.0F};
    float duck_release_ms{420.0F};
    float dry_safety_blend{0.22F};
    float target_lufs{-16.0F};
    float max_makeup_gain_db{9.0F};
    float output_ceiling_dbfs{-1.0F};
    float limiter_lookahead_ms{5.0F};
    float limiter_release_ms{90.0F};
};

// Stateful, allocation-free streaming core for the native DSP engine.
class DspEngine final {
public:
    explicit DspEngine(float sample_rate, ListeningMode mode = ListeningMode::SmartBalance);
    ~DspEngine();
    DspEngine(const DspEngine&) = delete;
    DspEngine& operator=(const DspEngine&) = delete;
    DspEngine(DspEngine&&) noexcept;
    DspEngine& operator=(DspEngine&&) noexcept;

    [[nodiscard]] float sample_rate() const noexcept;
    [[nodiscard]] const ModeSettings& settings() const noexcept;
    void set_mode(ListeningMode mode) noexcept;
    void reset() noexcept;

    // Input and output may alias. They must have equal frame counts.
    void process(std::span<const StereoFrame> input, std::span<StereoFrame> output);

    // Optional per-frame speech confidence sidechain. Values outside [0, 1]
    // are clamped. Pass an empty span to use the built-in spectral fallback.
    void process(std::span<const StereoFrame> input,
                 std::span<StereoFrame> output,
                 std::span<const float> dialogue_confidence);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace clearvoice
