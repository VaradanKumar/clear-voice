#pragma once

#include "clearvoice/dsp_engine.h"
#include "clearvoice/ring_buffer.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace clearvoice {

struct AudioEndpoint {
    std::wstring id;
    std::wstring name;
};

enum class CaptureSourceMode {
    CaptureDevice,       // Standard WASAPI capture endpoint (e.g., paired virtual capture)
    LoopbackDevice,      // WASAPI loopback capture from a separate render endpoint
    ControlledTestTone,  // Driver-free deterministic test signal for hardware verification
};

struct RouterStatus {
    bool running{};
    bool bypass{};
    float capture_sample_rate{};
    float render_sample_rate{};
    float ring_fill_frames{};
    float ring_capacity_frames{};
    float drift_ratio{1.0F};
    float estimated_latency_ms{};
    std::uint64_t underruns{};
    std::uint64_t overruns{};
    std::uint64_t recoveries{};
};

class WasapiRouter final {
public:
    WasapiRouter();
    ~WasapiRouter();

    WasapiRouter(const WasapiRouter&) = delete;
    WasapiRouter& operator=(const WasapiRouter&) = delete;

    [[nodiscard]] std::vector<AudioEndpoint> enumerate_render_devices();
    [[nodiscard]] std::vector<AudioEndpoint> enumerate_capture_devices();
    [[nodiscard]] std::wstring default_render_device();

    bool start(ListeningMode mode = ListeningMode::SmartBalance,
               const std::wstring& render_device_id = {},
               CaptureSourceMode source_mode = CaptureSourceMode::CaptureDevice,
               const std::wstring& capture_device_id = {});
    void stop() noexcept;
    bool switch_render_device(const std::wstring& render_device_id);
    void set_mode(ListeningMode mode) noexcept;
    void set_bypass(bool bypass) noexcept;
    [[nodiscard]] bool bypass() const noexcept;
    [[nodiscard]] RouterStatus status() const noexcept;
    [[nodiscard]] std::string last_error() const;

private:
    void run_capture();
    void run_controlled_source();
    void run_render();
    void set_last_error(const std::string& msg);

    std::atomic<bool> stop_requested_{false};
    std::thread capture_worker_;
    std::thread render_worker_;
    std::atomic<bool> running_{false};
    std::atomic<bool> bypass_{false};
    std::atomic<int> listening_mode_{static_cast<int>(ListeningMode::SmartBalance)};
    CaptureSourceMode source_mode_{CaptureSourceMode::CaptureDevice};
    std::wstring render_device_id_;
    std::wstring capture_device_id_;
    // 40 ms capacity at 48 kHz; the controller targets half-full (20 ms).
    // This leaves recovery headroom without imposing the former 200 ms queue.
    SpscRingBuffer<StereoFrame> ring_{1920};
    std::atomic<float> capture_sample_rate_{48000.0F};
    std::atomic<float> render_sample_rate_{48000.0F};
    std::atomic<float> ring_fill_frames_{0.0F};
    std::atomic<float> ring_capacity_frames_{0.0F};
    std::atomic<float> drift_ratio_{1.0F};
    std::atomic<float> estimated_latency_ms_{0.0F};
    std::atomic<std::uint64_t> underruns_{0};
    std::atomic<std::uint64_t> overruns_{0};
    std::atomic<std::uint64_t> recoveries_{0};
    mutable std::mutex error_mutex_;
    std::string last_error_;
};

}  // namespace clearvoice
