#include "clearvoice/dsp_engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace clearvoice {
namespace {

constexpr float kMinDb = -90.0F;

[[nodiscard]] float db_to_linear(float db) noexcept {
    return std::pow(10.0F, db / 20.0F);
}

[[nodiscard]] float linear_to_db(float linear) noexcept {
    return 20.0F * std::log10(std::max(linear, 1.0e-9F));
}

struct Biquad {
    float b0{1.0F};
    float b1{};
    float b2{};
    float a1{};
    float a2{};
    std::array<float, 2> x1{};
    std::array<float, 2> x2{};
    std::array<float, 2> y1{};
    std::array<float, 2> y2{};

    [[nodiscard]] static Biquad lowpass(float cutoff_hz, float sample_rate) noexcept {
        return design(cutoff_hz, sample_rate, false);
    }

    [[nodiscard]] static Biquad highpass(float cutoff_hz, float sample_rate) noexcept {
        return design(cutoff_hz, sample_rate, true);
    }

    [[nodiscard]] static Biquad peaking(float frequency_hz, float gain_db, float sample_rate) noexcept {
        const float frequency = std::clamp(frequency_hz, 5.0F, sample_rate * 0.45F);
        const float omega = 2.0F * std::numbers::pi_v<float> * frequency / sample_rate;
        const float cosine = std::cos(omega);
        const float sine = std::sin(omega);
        const float q = 0.9F;
        const float alpha = sine / (2.0F * q);
        const float a = std::pow(10.0F, gain_db / 40.0F);
        const float a0 = 1.0F + alpha / a;
        Biquad filter;
        filter.b0 = (1.0F + alpha * a) / a0;
        filter.b1 = (-2.0F * cosine) / a0;
        filter.b2 = (1.0F - alpha * a) / a0;
        filter.a1 = (-2.0F * cosine) / a0;
        filter.a2 = (1.0F - alpha / a) / a0;
        return filter;
    }

    void reset() noexcept { x1 = {}; x2 = {}; y1 = {}; y2 = {}; }

    [[nodiscard]] StereoFrame process(StereoFrame frame) noexcept {
        return {process_one(frame.left, 0), process_one(frame.right, 1)};
    }

private:
    [[nodiscard]] static Biquad design(float cutoff_hz, float sample_rate, bool highpass) noexcept {
        const float frequency = std::clamp(cutoff_hz, 5.0F, sample_rate * 0.45F);
        const float omega = 2.0F * std::numbers::pi_v<float> * frequency / sample_rate;
        const float cosine = std::cos(omega);
        const float sine = std::sin(omega);
        const float q = std::numbers::sqrt2_v<float> * 0.5F;
        const float alpha = sine / (2.0F * q);
        const float a0 = 1.0F + alpha;
        Biquad filter;
        if (highpass) {
            filter.b0 = ((1.0F + cosine) * 0.5F) / a0;
            filter.b1 = (-(1.0F + cosine)) / a0;
            filter.b2 = filter.b0;
        } else {
            filter.b0 = ((1.0F - cosine) * 0.5F) / a0;
            filter.b1 = (1.0F - cosine) / a0;
            filter.b2 = filter.b0;
        }
        filter.a1 = (-2.0F * cosine) / a0;
        filter.a2 = (1.0F - alpha) / a0;
        return filter;
    }

    [[nodiscard]] float process_one(float input, std::size_t channel) noexcept {
        const float output = b0 * input + b1 * x1[channel] + b2 * x2[channel]
            - a1 * y1[channel] - a2 * y2[channel];
        x2[channel] = x1[channel];
        x1[channel] = input;
        y2[channel] = y1[channel];
        y1[channel] = output;
        return output;
    }
};

struct Lr4Split {
    Biquad low_1;
    Biquad low_2;
    Biquad high_1;
    Biquad high_2;

    explicit Lr4Split(float cutoff_hz, float sample_rate)
        : low_1(Biquad::lowpass(cutoff_hz, sample_rate)),
          low_2(Biquad::lowpass(cutoff_hz, sample_rate)),
          high_1(Biquad::highpass(cutoff_hz, sample_rate)),
          high_2(Biquad::highpass(cutoff_hz, sample_rate)) {}

    void reset() noexcept { low_1.reset(); low_2.reset(); high_1.reset(); high_2.reset(); }

    void process(StereoFrame input, StereoFrame& low, StereoFrame& high) noexcept {
        low = low_2.process(low_1.process(input));
        high = high_2.process(high_1.process(input));
    }
};

struct BandCompressor {
    CompressorSettings settings{};
    float sample_rate{};
    float rms_power{};
    float gain_reduction_db{};

    BandCompressor(float rate, CompressorSettings config) : settings(config), sample_rate(rate) {}

    void reset() noexcept { rms_power = 0.0F; gain_reduction_db = 0.0F; }

    [[nodiscard]] StereoFrame process(StereoFrame frame) noexcept {
        const float instant_power = 0.5F * (frame.left * frame.left + frame.right * frame.right);
        const float rms_alpha = std::exp(-1.0F / (0.025F * sample_rate));
        rms_power = rms_alpha * rms_power + (1.0F - rms_alpha) * instant_power;
        const float level_db = linear_to_db(std::sqrt(std::max(rms_power, 1.0e-12F)));
        const float desired_gr = soft_knee(level_db);
        const float time_ms = desired_gr > gain_reduction_db ? settings.attack_ms : settings.release_ms;
        const float smoothing = std::exp(-1.0F / (std::max(time_ms, 0.1F) * 0.001F * sample_rate));
        gain_reduction_db = smoothing * gain_reduction_db + (1.0F - smoothing) * desired_gr;
        const float gain = db_to_linear(-gain_reduction_db);
        return {frame.left * gain, frame.right * gain};
    }

private:
    [[nodiscard]] float soft_knee(float level_db) const noexcept {
        const float knee = std::max(settings.knee_db, 0.5F);
        const float half_knee = knee * 0.5F;
        const float over = level_db - settings.threshold_db;
        const float slope = 1.0F - 1.0F / std::max(settings.ratio, 1.01F);
        if (over <= -half_knee) return 0.0F;
        if (over >= half_knee) return slope * over;
        const float inside = over + half_knee;
        return slope * inside * inside / (2.0F * knee);
    }
};

[[nodiscard]] ModeSettings make_mode(ListeningMode mode) noexcept {
    float threshold = -20.0F;
    float ratio = 2.8F;
    float attack = 12.0F;
    float release = 220.0F;
    float ceiling = -1.0F;
    float target_lufs = -16.0F;
    float highpass = 85.0F;
    float presence_hz = 3000.0F;
    float presence_db = 2.8F;
    float makeup_db = 1.8F;
    float music_duck = 5.5F;
    float effects_duck = 6.5F;
    float duck_attack = 18.0F;
    float duck_hold = 180.0F;
    float duck_release = 420.0F;
    float dry_blend = 0.22F;
    float max_makeup = 9.0F;
    float lookahead = 5.0F;
    float limiter_release = 90.0F;
    switch (mode) {
        case ListeningMode::DialogueBoost:
            threshold = -19.0F; ratio = 3.2F; attack = 10.0F; release = 200.0F;
            target_lufs = -15.5F; highpass = 95.0F; presence_hz = 3100.0F; presence_db = 4.2F;
            makeup_db = 3.2F; music_duck = 8.5F; effects_duck = 9.5F;
            duck_attack = 14.0F; duck_hold = 220.0F; duck_release = 460.0F;
            dry_blend = 0.16F; max_makeup = 10.5F; break;
        case ListeningMode::Cinema:
            threshold = -14.0F; ratio = 2.0F; attack = 18.0F; release = 280.0F;
            target_lufs = -18.0F; highpass = 75.0F; presence_hz = 2900.0F; presence_db = 1.6F;
            makeup_db = 0.8F; music_duck = 2.5F; effects_duck = 3.0F;
            duck_attack = 25.0F; duck_hold = 160.0F; duck_release = 500.0F;
            dry_blend = 0.40F; max_makeup = 5.5F; lookahead = 6.0F; limiter_release = 110.0F; break;
        case ListeningMode::Night:
            threshold = -26.0F; ratio = 4.8F; attack = 8.0F; release = 180.0F; ceiling = -1.5F;
            target_lufs = -14.5F; highpass = 90.0F; presence_hz = 3000.0F; presence_db = 3.0F;
            makeup_db = 2.5F; music_duck = 5.0F; effects_duck = 7.5F;
            duck_attack = 12.0F; duck_hold = 200.0F; duck_release = 420.0F;
            dry_blend = 0.22F; max_makeup = 11.0F; lookahead = 6.0F; limiter_release = 80.0F; break;
        case ListeningMode::VolumeLeveler:
            threshold = -24.0F; ratio = 3.8F; attack = 10.0F; release = 240.0F;
            target_lufs = -15.5F; highpass = 80.0F; presence_hz = 2800.0F; presence_db = 1.2F;
            makeup_db = 1.0F; music_duck = 1.5F; effects_duck = 2.0F;
            duck_attack = 25.0F; duck_hold = 140.0F; duck_release = 480.0F;
            dry_blend = 0.45F; max_makeup = 10.0F; break;
        case ListeningMode::SmartBalance: break;
    }
    ModeSettings settings{
        {threshold - 2.0F, 1.0F + (ratio - 1.0F) * 1.25F, 6.0F, std::max(4.0F, attack * 0.7F), release},
        {threshold + 3.0F, 1.0F + (ratio - 1.0F) * 0.70F, 8.0F, attack * 1.2F, release * 1.15F},
        {threshold, ratio, 6.0F, std::max(3.0F, attack * 0.65F), release * 0.85F},
    };
    settings.dialogue_highpass_hz = highpass;
    settings.dialogue_presence_hz = presence_hz;
    settings.dialogue_presence_db = presence_db;
    settings.dialogue_makeup_db = makeup_db;
    settings.music_duck_max_db = music_duck;
    settings.effects_duck_max_db = effects_duck;
    settings.duck_attack_ms = duck_attack;
    settings.duck_hold_ms = duck_hold;
    settings.duck_release_ms = duck_release;
    settings.dry_safety_blend = dry_blend;
    settings.target_lufs = target_lufs;
    settings.max_makeup_gain_db = max_makeup;
    settings.output_ceiling_dbfs = ceiling;
    settings.limiter_lookahead_ms = lookahead;
    settings.limiter_release_ms = limiter_release;
    return settings;
}

}  // namespace

class DspEngine::Impl final {
public:
    Impl(float rate, ListeningMode mode)
        : sample_rate(rate), settings(make_mode(mode)),
          split_low(180.0F, rate), split_high(4200.0F, rate),
          low_compressor(rate, settings.low_band), mid_compressor(rate, settings.mid_band),
          high_compressor(rate, settings.high_band),
          dialogue_highpass(Biquad::highpass(settings.dialogue_highpass_hz, rate)),
          dialogue_presence(Biquad::peaking(settings.dialogue_presence_hz, settings.dialogue_presence_db, rate)),
          limiter_delay(std::max<std::size_t>(
              1, static_cast<std::size_t>(std::round(0.010F * rate)))) {}

    float sample_rate;
    ModeSettings settings;
    Lr4Split split_low;
    Lr4Split split_high;
    BandCompressor low_compressor;
    BandCompressor mid_compressor;
    BandCompressor high_compressor;
    Biquad dialogue_highpass;
    Biquad dialogue_presence;
    std::vector<StereoFrame> limiter_delay;
    std::array<StereoFrame, 4> tp_history{};
    std::size_t limiter_write_pos{};
    float fallback_rms_power{};
    float dialogue_gain_db{};
    float duck_gain_db{};
    float loudness_power{};
    float loudness_gain_db{};
    float limiter_gain_db{};
    std::size_t loudness_frame_count{};

    void reconfigure(ListeningMode mode) noexcept {
        settings = make_mode(mode);
        low_compressor.settings = settings.low_band;
        mid_compressor.settings = settings.mid_band;
        high_compressor.settings = settings.high_band;
        dialogue_highpass = Biquad::highpass(settings.dialogue_highpass_hz, sample_rate);
        dialogue_presence = Biquad::peaking(settings.dialogue_presence_hz, settings.dialogue_presence_db, sample_rate);
        reset();
    }

    void reset() noexcept {
        split_low.reset(); split_high.reset();
        low_compressor.reset(); mid_compressor.reset(); high_compressor.reset();
        dialogue_highpass.reset();
        dialogue_presence.reset();
        std::fill(limiter_delay.begin(), limiter_delay.end(), StereoFrame{});
        tp_history = {};
        limiter_write_pos = 0;
        fallback_rms_power = 0.0F;
        dialogue_gain_db = 0.0F;
        duck_gain_db = 0.0F;
        loudness_power = 0.0F;
        loudness_gain_db = 0.0F;
        limiter_gain_db = 0.0F;
        loudness_frame_count = 0;
    }
};

DspEngine::DspEngine(float sample_rate, ListeningMode mode) {
    if (!(sample_rate > 8000.0F) || !std::isfinite(sample_rate)) {
        throw std::invalid_argument("sample_rate must be finite and above 8 kHz");
    }
    impl_ = std::make_unique<Impl>(sample_rate, mode);
}

DspEngine::~DspEngine() = default;
DspEngine::DspEngine(DspEngine&&) noexcept = default;
DspEngine& DspEngine::operator=(DspEngine&&) noexcept = default;

float DspEngine::sample_rate() const noexcept { return impl_->sample_rate; }
const ModeSettings& DspEngine::settings() const noexcept { return impl_->settings; }
void DspEngine::set_mode(ListeningMode mode) noexcept { impl_->reconfigure(mode); }
void DspEngine::reset() noexcept { impl_->reset(); }

void DspEngine::process(std::span<const StereoFrame> input,
                        std::span<StereoFrame> output,
                        std::span<const float> dialogue_confidence) {
    if (input.size() != output.size()) throw std::invalid_argument("input and output frame counts must match");
    if (!dialogue_confidence.empty() && dialogue_confidence.size() != input.size()) {
        throw std::invalid_argument("dialogue_confidence frame count must match input");
    }
    const float ceiling = db_to_linear(impl_->settings.output_ceiling_dbfs);
    for (std::size_t index = 0; index < input.size(); ++index) {
        StereoFrame low{};
        StereoFrame mid_high{};
        StereoFrame mid{};
        StereoFrame high{};
        impl_->split_low.process(input[index], low, mid_high);
        impl_->split_high.process(mid_high, mid, high);
        const StereoFrame low_out = impl_->low_compressor.process(low);
        const StereoFrame mid_out = impl_->mid_compressor.process(mid);
        const StereoFrame high_out = impl_->high_compressor.process(high);

        float confidence = 0.0F;
        if (!dialogue_confidence.empty()) {
            confidence = std::clamp(dialogue_confidence[index], 0.0F, 1.0F);
        } else {
            const float mid_power = 0.5F * (mid.left * mid.left + mid.right * mid.right);
            const float alpha = std::exp(-1.0F / (0.025F * impl_->sample_rate));
            impl_->fallback_rms_power = alpha * impl_->fallback_rms_power + (1.0F - alpha) * mid_power;
            const float mid_db = linear_to_db(std::sqrt(std::max(impl_->fallback_rms_power, 1.0e-12F)));
            confidence = std::clamp((mid_db + 54.0F) / 14.0F, 0.0F, 1.0F);
        }

        StereoFrame dialogue = impl_->dialogue_highpass.process(input[index]);
        dialogue = impl_->dialogue_presence.process(dialogue);
        const float dialogue_mix = 0.35F + 0.65F * confidence;
        dialogue.left = input[index].left * (1.0F - dialogue_mix) + dialogue.left * dialogue_mix;
        dialogue.right = input[index].right * (1.0F - dialogue_mix) + dialogue.right * dialogue_mix;

        const float local_power = 0.5F * (dialogue.left * dialogue.left + dialogue.right * dialogue.right);
        const float dialogue_db = linear_to_db(std::sqrt(std::max(local_power, 1.0e-12F)));
        const float below_threshold = std::max(0.0F, -26.0F - dialogue_db);
        float desired_dialogue_db = below_threshold * 0.5F;
        desired_dialogue_db = std::min(desired_dialogue_db, 6.5F * 1.0F);
        const float floor_taper = std::clamp((dialogue_db + 54.0F) / 10.0F, 0.0F, 1.0F);
        desired_dialogue_db *= floor_taper * confidence;
        desired_dialogue_db += impl_->settings.dialogue_makeup_db * confidence;
        const float dlg_smoothing = desired_dialogue_db < impl_->dialogue_gain_db
            ? std::exp(-1.0F / (0.015F * impl_->sample_rate))
            : std::exp(-1.0F / (0.140F * impl_->sample_rate));
        impl_->dialogue_gain_db = dlg_smoothing * impl_->dialogue_gain_db
            + (1.0F - dlg_smoothing) * desired_dialogue_db;
        const float dialogue_gain = db_to_linear(impl_->dialogue_gain_db);
        dialogue.left *= dialogue_gain;
        dialogue.right *= dialogue_gain;

        const float duck_driver = confidence;
        const float desired_duck_db = -std::max(
            impl_->settings.music_duck_max_db,
            impl_->settings.effects_duck_max_db) * duck_driver;
        const float duck_smoothing = desired_duck_db < impl_->duck_gain_db
            ? std::exp(-1.0F / (std::max(impl_->settings.duck_attack_ms, 0.1F) * 0.001F * impl_->sample_rate))
            : std::exp(-1.0F / (std::max(impl_->settings.duck_release_ms, 0.1F) * 0.001F * impl_->sample_rate));
        impl_->duck_gain_db = duck_smoothing * impl_->duck_gain_db
            + (1.0F - duck_smoothing) * desired_duck_db;
        const float duck_gain = db_to_linear(impl_->duck_gain_db);

        StereoFrame processed{
            low_out.left + (mid_out.left + high_out.left) * duck_gain,
            low_out.right + (mid_out.right + high_out.right) * duck_gain,
        };
        const float dry_blend = std::clamp(impl_->settings.dry_safety_blend, 0.0F, 0.65F);
        StereoFrame mixed{
            processed.left * (1.0F - dry_blend) + input[index].left * dry_blend,
            processed.right * (1.0F - dry_blend) + input[index].right * dry_blend,
        };
        mixed.left += dialogue.left * dry_blend * confidence;
        mixed.right += dialogue.right * dry_blend * confidence;

        const float block_step = 0.010F * impl_->sample_rate;
        const float loudness_power = 0.5F * (mixed.left * mixed.left + mixed.right * mixed.right);
        if (impl_->loudness_frame_count % static_cast<std::size_t>(std::max(block_step, 1.0F)) == 0) {
            const float inst_lufs = -0.691F + 10.0F * std::log10(std::max(loudness_power, 1.0e-12F));
            if (inst_lufs > -54.0F) {
                const float alpha = std::exp(-0.010F / 1.8F);
                impl_->loudness_power = alpha * impl_->loudness_power + (1.0F - alpha) * loudness_power;
                const float est_lufs = -0.691F + 10.0F * std::log10(std::max(impl_->loudness_power, 1.0e-12F));
                float target_gain = std::clamp(
                    impl_->settings.target_lufs - est_lufs,
                    -12.0F,
                    impl_->settings.max_makeup_gain_db);
                const float gain_alpha = target_gain < impl_->loudness_gain_db
                    ? std::exp(-0.010F / 0.25F)
                    : std::exp(-0.010F / 1.40F);
                impl_->loudness_gain_db = gain_alpha * impl_->loudness_gain_db
                    + (1.0F - gain_alpha) * target_gain;
            }
        }
        impl_->loudness_frame_count++;
        const float loudness_gain = db_to_linear(impl_->loudness_gain_db);
        mixed.left *= loudness_gain;
        mixed.right *= loudness_gain;

        // 4x oversampled Catmull-Rom cubic inter-sample true-peak detection on mixed signal
        impl_->tp_history[0] = impl_->tp_history[1];
        impl_->tp_history[1] = impl_->tp_history[2];
        impl_->tp_history[2] = impl_->tp_history[3];
        impl_->tp_history[3] = mixed;

        const auto catmull_peak = [](float p0, float p1, float p2, float p3) noexcept {
            float peak = std::max(std::abs(p1), std::abs(p2));
            for (const float t : {0.25F, 0.50F, 0.75F}) {
                const float t2 = t * t;
                const float t3 = t2 * t;
                const float v = 0.5F * ((2.0F * p1) + (-p0 + p2) * t
                    + (2.0F * p0 - 5.0F * p1 + 4.0F * p2 - p3) * t2
                    + (-p0 + 3.0F * p1 - 3.0F * p2 + p3) * t3);
                peak = std::max(peak, std::abs(v));
            }
            return peak;
        };

        const float tp_l = catmull_peak(
            impl_->tp_history[0].left, impl_->tp_history[1].left,
            impl_->tp_history[2].left, impl_->tp_history[3].left);
        const float tp_r = catmull_peak(
            impl_->tp_history[0].right, impl_->tp_history[1].right,
            impl_->tp_history[2].right, impl_->tp_history[3].right);
        const float true_peak = std::max({std::abs(mixed.left), std::abs(mixed.right), tp_l, tp_r});

        const std::size_t lookahead = std::clamp<std::size_t>(
            static_cast<std::size_t>(std::round(impl_->settings.limiter_lookahead_ms * 0.001F * impl_->sample_rate)),
            1, impl_->limiter_delay.size());
        const StereoFrame delayed = impl_->limiter_delay[impl_->limiter_write_pos];
        impl_->limiter_delay[impl_->limiter_write_pos] = mixed;
        impl_->limiter_write_pos = (impl_->limiter_write_pos + 1) % lookahead;

        const float required_gain = std::min(1.0F, ceiling / std::max(true_peak, 1.0e-9F));
        if (required_gain < db_to_linear(impl_->limiter_gain_db)) {
            impl_->limiter_gain_db = linear_to_db(
                std::min(required_gain, 0.25F * db_to_linear(impl_->limiter_gain_db) + 0.75F * required_gain));
        } else {
            const float release_samples = std::max(impl_->settings.limiter_release_ms * 0.001F * impl_->sample_rate, 1.0F);
            const float release_alpha = std::exp(-1.0F / release_samples);
            const float released = release_alpha * db_to_linear(impl_->limiter_gain_db)
                + (1.0F - release_alpha) * required_gain;
            impl_->limiter_gain_db = linear_to_db(std::min(required_gain, released));
        }
        const float limiter_gain = db_to_linear(impl_->limiter_gain_db);
        output[index] = {
            std::clamp(delayed.left * limiter_gain, -ceiling, ceiling),
            std::clamp(delayed.right * limiter_gain, -ceiling, ceiling),
        };
    }
}

void DspEngine::process(std::span<const StereoFrame> input, std::span<StereoFrame> output) {
    process(input, output, std::span<const float>{});
}

}  // namespace clearvoice
