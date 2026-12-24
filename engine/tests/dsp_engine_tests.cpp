#include "clearvoice/deepfilter_sidechain.h"
#include "clearvoice/dsp_engine.h"
#include "clearvoice/audio_format.h"
#include "clearvoice/resampler.h"
#include "clearvoice/ring_buffer.h"
#include "clearvoice/wasapi_router.h"

#include <array>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "CHECK FAILED at line " << __LINE__ << ": " << #cond << "\n";            \
            return 1;                                                                              \
        }                                                                                          \
    } while (false)

#ifdef assert
#undef assert
#endif
#define assert CHECK

int main() {
    using clearvoice::DspEngine;
    using clearvoice::ListeningMode;
    using clearvoice::SpscRingBuffer;
    using clearvoice::StereoFrame;

    SpscRingBuffer<StereoFrame> ring(8);
    std::array<StereoFrame, 8> ring_input{};
    std::array<StereoFrame, 8> ring_output{};
    for (std::size_t i = 0; i < ring_input.size(); ++i) {
        ring_input[i] = {static_cast<float>(i), -static_cast<float>(i)};
    }
    assert(ring.push(ring_input.data(), ring_input.size()));
    assert(ring.readable() == ring_input.size());
    assert(!ring.push(ring_input.data(), 1));
    assert(ring.pop(ring_output.data(), 3));
    assert(ring.readable() == 5);
    assert(ring_output[0].left == 0.0F);
    assert(ring_output[2].left == 2.0F);

    const std::array<StereoFrame, 2> stereo_frames{{{0.5F, -0.5F}, {1.0F, -1.0F}}};
    std::array<float, 8> multichannel_float;
    multichannel_float.fill(1.0F);
    clearvoice::write_stereo_interleaved(
        std::span<const StereoFrame>(stereo_frames),
        std::span<float>(multichannel_float),
        4);
    assert(multichannel_float[0] == 0.5F && multichannel_float[1] == -0.5F);
    assert(multichannel_float[2] == 0.0F && multichannel_float[3] == 0.0F);
    assert(multichannel_float[4] == 1.0F && multichannel_float[5] == -1.0F);
    assert(multichannel_float[6] == 0.0F && multichannel_float[7] == 0.0F);

    std::array<std::int16_t, 4> stereo_pcm16{};
    clearvoice::write_stereo_interleaved(
        std::span<const StereoFrame>(stereo_frames),
        std::span<std::int16_t>(stereo_pcm16),
        2);
    assert(stereo_pcm16[0] == 16383 && stereo_pcm16[1] == -16383);
    assert(stereo_pcm16[2] == 32767 && stereo_pcm16[3] == -32767);

    clearvoice::PiDriftController drift(2400.0F, 0.00004F, 0.000001F);
    const float overfull_ratio = drift.update(3000);
    const float target_ratio = drift.update(2400);
    assert(overfull_ratio >= 0.9990F && overfull_ratio <= 1.0010F);
    assert(target_ratio >= 0.9990F && target_ratio <= 1.0010F);

    DspEngine engine(48'000.0F, ListeningMode::SmartBalance);
    std::array<StereoFrame, 480> input{};
    std::array<StereoFrame, 480> output{};
    for (std::size_t index = 0; index < input.size(); ++index) {
        const float sample = 0.95F * std::sin(static_cast<float>(index) * 0.1F);
        input[index] = {sample, sample};
    }
    engine.process(input, output);
    for (const auto frame : output) {
        assert(std::isfinite(frame.left));
        assert(std::isfinite(frame.right));
        assert(std::abs(frame.left) <= 0.8913F);
        assert(std::abs(frame.right) <= 0.8913F);
    }

    engine.set_mode(ListeningMode::Night);
    engine.process(input, output);
    for (const auto frame : output) assert(std::abs(frame.left) <= 0.8415F);

    // Stateful processing must be invariant to realistic callback block sizes.
    std::vector<StereoFrame> program(48'000);
    for (std::size_t index = 0; index < program.size(); ++index) {
        const float t = static_cast<float>(index) / 48'000.0F;
        program[index] = {0.7F * std::sin(2.0F * 3.14159265F * 110.0F * t),
                          0.55F * std::sin(2.0F * 3.14159265F * 900.0F * t)};
    }
    std::vector<StereoFrame> whole(program.size());
    std::vector<StereoFrame> chunked(program.size());
    DspEngine whole_engine(48'000.0F);
    DspEngine chunked_engine(48'000.0F);
    whole_engine.process(program, whole);
    for (std::size_t offset = 0; offset < program.size(); offset += 480) {
        const std::size_t count = std::min<std::size_t>(480, program.size() - offset);
        chunked_engine.process(std::span{program}.subspan(offset, count), std::span{chunked}.subspan(offset, count));
    }
    for (std::size_t index = 0; index < program.size(); ++index) {
        assert(std::abs(whole[index].left - chunked[index].left) < 1.0e-6F);
        assert(std::abs(whole[index].right - chunked[index].right) < 1.0e-6F);
    }

    const auto start = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < 20; ++iteration) whole_engine.process(program, whole);
    const auto elapsed = std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
    assert(elapsed < 20.0F);  // 20 seconds of audio must process faster than real time.

    // External dialogue-confidence sidechain and fallback both remain bounded.
    std::vector<StereoFrame> sidechain_input(48'000);
    std::vector<float> confidence(sidechain_input.size(), 1.0F);
    std::vector<StereoFrame> sidechain_output(sidechain_input.size());
    for (std::size_t index = 0; index < sidechain_input.size(); ++index) {
        sidechain_input[index] = {0.2F * std::sin(2.0F * 3.14159265F * 1000.0F *
                                               static_cast<float>(index) / 48'000.0F),
                                  0.2F * std::sin(2.0F * 3.14159265F * 1000.0F *
                                               static_cast<float>(index) / 48'000.0F)};
    }
    DspEngine sidechain_engine(48'000.0F, ListeningMode::DialogueBoost);
    sidechain_engine.process(sidechain_input, sidechain_output, confidence);
    for (const auto frame : sidechain_output) {
        assert(std::isfinite(frame.left));
        assert(std::isfinite(frame.right));
        assert(std::abs(frame.left) <= 1.0F);
        assert(std::abs(frame.right) <= 1.0F);
    }

    DspEngine fallback_engine(48'000.0F);
    fallback_engine.process(sidechain_input, sidechain_output);
    for (const auto frame : sidechain_output) {
        assert(std::isfinite(frame.left));
        assert(std::isfinite(frame.right));
        assert(std::abs(frame.left) <= 1.0F);
        assert(std::abs(frame.right) <= 1.0F);
    }

    // A full-scale transient must remain under the Night mode ceiling.
    DspEngine limiter_engine(48'000.0F, ListeningMode::Night);
    std::array<StereoFrame, 4096> impulse{};
    std::array<StereoFrame, 4096> limited{};
    impulse[2048] = {1.0F, -1.0F};
    limiter_engine.process(impulse, limited);
    for (const auto frame : limited) {
        assert(std::abs(frame.left) <= 0.8415F);
        assert(std::abs(frame.right) <= 0.8415F);
    }

    // Optional DeepFilterNet3 sidechain must fail safely to DSP-only when DLL is absent.
    clearvoice::DeepFilterSidechain missing_df("nonexistent_deepfilter.dll", "nonexistent.tar.gz");
    assert(!missing_df.is_available());
    assert(missing_df.hop_size() == 0);
    std::vector<float> missing_conf;
    assert(!missing_df.compute_confidence(sidechain_input, missing_conf));
    assert(missing_conf.empty());

    // All 5 listening modes must remain finite and bounded.
    for (const auto mode : {ListeningMode::SmartBalance, ListeningMode::DialogueBoost,
                            ListeningMode::Cinema, ListeningMode::Night, ListeningMode::VolumeLeveler}) {
        DspEngine mode_engine(48'000.0F, mode);
        mode_engine.process(program, whole);
        for (const auto frame : whole) {
            assert(std::isfinite(frame.left) && std::isfinite(frame.right));
            assert(std::abs(frame.left) <= 0.90F && std::abs(frame.right) <= 0.90F);
        }
    }

    // 60-second streaming stability & CPU RTF benchmark in 10 ms (480-frame) blocks.
    DspEngine bench_engine(48'000.0F, ListeningMode::SmartBalance);
    std::array<StereoFrame, 480> block_out{};
    const auto bench_start = std::chrono::steady_clock::now();
    for (int sec = 0; sec < 60; ++sec) {
        for (std::size_t offset = 0; offset < program.size(); offset += 480) {
            bench_engine.process(std::span{program}.subspan(offset, 480), block_out);
        }
    }
    const double bench_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bench_start).count();
    const double rtf = bench_sec / 60.0;
    std::cout << "Native C++20 60s SmartBalance benchmark: " << bench_sec << "s (RTF=" << rtf << ")\n";
    assert(rtf < 0.25);

    // AdaptiveResampler 44.1 kHz -> 48 kHz conversion & bounded output
    clearvoice::AdaptiveResampler resampler;
    std::vector<StereoFrame> rs_in(441);
    std::vector<StereoFrame> rs_out(480);
    for (std::size_t i = 0; i < rs_in.size(); ++i) {
        const float s = 0.5F * std::sin(2.0F * 3.14159265F * 440.0F * static_cast<float>(i) / 44100.0F);
        rs_in[i] = {s, -s};
    }
    const auto rs_res = resampler.process(rs_in.data(), rs_in.size(), rs_out.data(), rs_out.size(), 44100.0 / 48000.0);
    assert(rs_res.consumed > 430 && rs_res.produced == 480);
    for (const auto f : rs_out) {
        assert(std::isfinite(f.left) && std::isfinite(f.right));
        assert(std::abs(f.left) <= 0.6F && std::abs(f.right) <= 0.6F);
    }

    // Milestone 4 WASAPI device enumeration & brief driver-free controlled-source smoke test
    clearvoice::WasapiRouter router;
    const auto render_devs = router.enumerate_render_devices();
    std::cout << "WASAPI active render devices: " << render_devs.size() << "\n";
    if (!render_devs.empty()) {
        assert(router.start(ListeningMode::SmartBalance, {}, clearvoice::CaptureSourceMode::ControlledTestTone));
        for (int wait_ms = 0; wait_ms < 1000 && router.status().estimated_latency_ms <= 0.0F; wait_ms += 25) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const auto st = router.status();
        std::cout << "WASAPI router running=" << st.running
                  << " cap_sr=" << st.capture_sample_rate
                  << " ren_sr=" << st.render_sample_rate
                  << " latency_ms=" << st.estimated_latency_ms
                  << " drift=" << st.drift_ratio
                  << " underruns=" << st.underruns
                  << " overruns=" << st.overruns
                  << " err='" << router.last_error() << "'\n";
        assert(st.running);
        assert(st.render_sample_rate >= 44100.0F);
        assert(st.estimated_latency_ms > 0.0F && st.estimated_latency_ms < 500.0F);
        router.set_bypass(true);
        assert(router.bypass());
        assert(router.switch_render_device(render_devs.front().id));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        assert(router.status().running);
        router.stop();
        assert(!router.status().running);
    }
}
