#include "clearvoice/wasapi_router.h"
#include "clearvoice/resampler.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <avrt.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <functiondiscoverykeys_devpkey.h>
#include <ksmedia.h>
#include <propidl.h>
#include <combaseapi.h>
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "avrt.lib")
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>

namespace clearvoice {

WasapiRouter::WasapiRouter() = default;

WasapiRouter::~WasapiRouter() {
    stop();
}

void WasapiRouter::set_mode(ListeningMode mode) noexcept {
    listening_mode_.store(static_cast<int>(mode), std::memory_order_relaxed);
}

void WasapiRouter::set_bypass(bool bypass) noexcept {
    bypass_.store(bypass, std::memory_order_relaxed);
}

bool WasapiRouter::bypass() const noexcept {
    return bypass_.load(std::memory_order_relaxed);
}

void WasapiRouter::set_last_error(const std::string& msg) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    last_error_ = msg;
}

std::string WasapiRouter::last_error() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return last_error_;
}

RouterStatus WasapiRouter::status() const noexcept {
    return {
        running_.load(std::memory_order_acquire),
        bypass_.load(std::memory_order_relaxed),
        capture_sample_rate_.load(std::memory_order_relaxed),
        render_sample_rate_.load(std::memory_order_relaxed),
        ring_fill_frames_.load(std::memory_order_relaxed),
        ring_capacity_frames_.load(std::memory_order_relaxed),
        drift_ratio_.load(std::memory_order_relaxed),
        estimated_latency_ms_.load(std::memory_order_relaxed),
        underruns_.load(std::memory_order_relaxed),
        overruns_.load(std::memory_order_relaxed),
        recoveries_.load(std::memory_order_relaxed),
    };
}

#ifdef _WIN32

namespace {

struct ComScope {
    HRESULT hr{E_FAIL};
    explicit ComScope() noexcept {
        hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    }
    ~ComScope() {
        if (hr == S_OK || hr == S_FALSE) {
            CoUninitialize();
        }
    }
    [[nodiscard]] bool ok() const noexcept {
        return SUCCEEDED(hr) || hr == RPC_E_CHANGED_MODE;
    }
};

struct DeviceInvalidatedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void com_check(HRESULT hr, const char* operation) {
    if (hr == AUDCLNT_E_DEVICE_INVALIDATED) {
        throw DeviceInvalidatedError(operation);
    }
    if (FAILED(hr)) {
        throw std::runtime_error(operation);
    }
}

enum class SampleFormatKind {
    Float32,
    Pcm16,
    Pcm32,
    Unsupported,
};

SampleFormatKind detect_sample_format(const WAVEFORMATEX* fmt) noexcept {
    if (fmt == nullptr) return SampleFormatKind::Unsupported;
    if (fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT && fmt->wBitsPerSample == 32) {
        return SampleFormatKind::Float32;
    }
    if (fmt->wFormatTag == WAVE_FORMAT_PCM && fmt->wBitsPerSample == 16) {
        return SampleFormatKind::Pcm16;
    }
    if (fmt->wFormatTag == WAVE_FORMAT_PCM && fmt->wBitsPerSample == 32) {
        return SampleFormatKind::Pcm32;
    }
    if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE && fmt->cbSize >= 22) {
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(fmt);
        if (IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) && fmt->wBitsPerSample == 32) {
            return SampleFormatKind::Float32;
        }
        if (IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_PCM)) {
            if (fmt->wBitsPerSample == 16) return SampleFormatKind::Pcm16;
            if (fmt->wBitsPerSample == 32) return SampleFormatKind::Pcm32;
        }
    }
    return SampleFormatKind::Unsupported;
}

IMMDeviceEnumerator* create_enumerator() {
    IMMDeviceEnumerator* enumerator = nullptr;
    com_check(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                               __uuidof(IMMDeviceEnumerator),
                               reinterpret_cast<void**>(&enumerator)),
              "CoCreateInstance(MMDeviceEnumerator)");
    return enumerator;
}

std::wstring device_name(IMMDevice* device) {
    IPropertyStore* properties = nullptr;
    if (FAILED(device->OpenPropertyStore(STGM_READ, &properties)) || properties == nullptr) {
        return L"";
    }
    PROPVARIANT value;
    PropVariantInit(&value);
    std::wstring name;
    if (SUCCEEDED(properties->GetValue(PKEY_Device_FriendlyName, &value)) &&
        value.vt == VT_LPWSTR && value.pwszVal != nullptr) {
        name = value.pwszVal;
    }
    PropVariantClear(&value);
    properties->Release();
    return name;
}

std::vector<AudioEndpoint> enumerate_devices(EDataFlow flow) {
    ComScope com;
    if (!com.ok()) return {};
    IMMDeviceEnumerator* enumerator = create_enumerator();
    IMMDeviceCollection* collection = nullptr;
    if (FAILED(enumerator->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &collection))) {
        enumerator->Release();
        return {};
    }

    std::vector<AudioEndpoint> devices;
    UINT count = 0;
    collection->GetCount(&count);
    for (UINT i = 0; i < count; ++i) {
        IMMDevice* device = nullptr;
        if (SUCCEEDED(collection->Item(i, &device)) && device != nullptr) {
            LPWSTR id = nullptr;
            if (SUCCEEDED(device->GetId(&id)) && id != nullptr) {
                devices.push_back({id, device_name(device)});
                CoTaskMemFree(id);
            }
            device->Release();
        }
    }
    collection->Release();
    enumerator->Release();
    return devices;
}

}  // namespace

std::vector<AudioEndpoint> WasapiRouter::enumerate_render_devices() {
    return enumerate_devices(eRender);
}

std::vector<AudioEndpoint> WasapiRouter::enumerate_capture_devices() {
    return enumerate_devices(eCapture);
}

std::wstring WasapiRouter::default_render_device() {
    ComScope com;
    if (!com.ok()) return {};
    IMMDeviceEnumerator* enumerator = create_enumerator();
    IMMDevice* device = nullptr;
    std::wstring id;
    if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(eRender, eMultimedia, &device)) &&
        device != nullptr) {
        LPWSTR device_id = nullptr;
        if (SUCCEEDED(device->GetId(&device_id)) && device_id != nullptr) {
            id = device_id;
            CoTaskMemFree(device_id);
        }
        device->Release();
    }
    enumerator->Release();
    return id;
}

bool WasapiRouter::start(ListeningMode mode,
                         const std::wstring& render_device_id,
                         CaptureSourceMode source_mode,
                         const std::wstring& capture_device_id) {
    if (running_.load(std::memory_order_acquire)) return true;
    stop_requested_.store(false, std::memory_order_release);
    listening_mode_.store(static_cast<int>(mode), std::memory_order_relaxed);
    source_mode_ = source_mode;
    render_device_id_ = render_device_id;
    capture_device_id_ = capture_device_id;
    ring_.clear();
    underruns_.store(0, std::memory_order_relaxed);
    overruns_.store(0, std::memory_order_relaxed);
    recoveries_.store(0, std::memory_order_relaxed);
    ring_fill_frames_.store(0.0F, std::memory_order_relaxed);
    ring_capacity_frames_.store(static_cast<float>(ring_.capacity()), std::memory_order_relaxed);
    set_last_error("");

    running_.store(true, std::memory_order_release);
    if (source_mode_ == CaptureSourceMode::ControlledTestTone) {
        capture_worker_ = std::thread([this] { run_controlled_source(); });
    } else {
        capture_worker_ = std::thread([this] { run_capture(); });
    }
    render_worker_ = std::thread([this] { run_render(); });
    return true;
}

void WasapiRouter::stop() noexcept {
    stop_requested_.store(true, std::memory_order_release);
    if (capture_worker_.joinable()) capture_worker_.join();
    if (render_worker_.joinable()) render_worker_.join();
    running_.store(false, std::memory_order_release);
}

bool WasapiRouter::switch_render_device(const std::wstring& render_device_id) {
    const auto mode = static_cast<ListeningMode>(listening_mode_.load(std::memory_order_relaxed));
    const bool was_bypass = bypass_.load(std::memory_order_relaxed);
    stop();
    bypass_.store(was_bypass, std::memory_order_relaxed);
    return start(mode, render_device_id, source_mode_, capture_device_id_);
}

void WasapiRouter::run_controlled_source() {
    constexpr float kRate = 48000.0F;
    constexpr std::size_t kBlockFrames = 240;  // 5 ms; avoids scheduler-induced test underruns.
    constexpr std::size_t kTargetQueuedFrames = 960;  // 20 ms of controlled-source headroom.
    capture_sample_rate_.store(kRate, std::memory_order_relaxed);

    std::vector<StereoFrame> block(kBlockFrames);
    double phase = 0.0;
    const double phase_inc = 2.0 * std::numbers::pi_v<double> * 440.0 / static_cast<double>(kRate);
    auto next_wake = std::chrono::steady_clock::now();

    while (!stop_requested_.load(std::memory_order_acquire)) {
        while (ring_.readable() < kTargetQueuedFrames && ring_.writable() >= kBlockFrames) {
            for (std::size_t i = 0; i < kBlockFrames; ++i) {
                const float sample = 0.08F * static_cast<float>(std::sin(phase));
                block[i] = {sample, sample};
                phase += phase_inc;
                if (phase >= 2.0 * std::numbers::pi_v<double>) {
                    phase -= 2.0 * std::numbers::pi_v<double>;
                }
            }
            if (!ring_.push(block.data(), block.size())) {
                overruns_.fetch_add(1, std::memory_order_relaxed);
            }
            ring_fill_frames_.store(static_cast<float>(ring_.readable()), std::memory_order_relaxed);
        }
        next_wake += std::chrono::milliseconds(5);
        std::this_thread::sleep_until(next_wake);
    }
}

void WasapiRouter::run_capture() {
    ComScope com;
    if (!com.ok()) {
        set_last_error("Capture thread COM initialization failed");
        return;
    }

    DWORD task_index = 0;
    HANDLE task = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_index);

    while (!stop_requested_.load(std::memory_order_acquire)) {
        IMMDeviceEnumerator* enumerator = nullptr;
        IMMDevice* capture_device = nullptr;
        IAudioClient* client = nullptr;
        IAudioCaptureClient* capture = nullptr;
        HANDLE event = nullptr;
        WAVEFORMATEX* mix_format = nullptr;

        try {
            enumerator = create_enumerator();
            if (!capture_device_id_.empty()) {
                com_check(enumerator->GetDevice(capture_device_id_.c_str(), &capture_device),
                          "capture selected endpoint");
            } else if (source_mode_ == CaptureSourceMode::LoopbackDevice) {
                com_check(enumerator->GetDefaultAudioEndpoint(eRender, eMultimedia, &capture_device),
                          "capture loopback default endpoint");
            } else {
                com_check(enumerator->GetDefaultAudioEndpoint(eCapture, eMultimedia, &capture_device),
                          "capture default endpoint");
            }

            com_check(capture_device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                               reinterpret_cast<void**>(&client)),
                      "capture activate");
            com_check(client->GetMixFormat(&mix_format), "capture format");

            DWORD stream_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
            if (source_mode_ == CaptureSourceMode::LoopbackDevice) {
                stream_flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
            }
            const REFERENCE_TIME buffer_duration = 10000LL * 20;
            com_check(client->Initialize(AUDCLNT_SHAREMODE_SHARED, stream_flags,
                                         buffer_duration, 0, mix_format, nullptr),
                      "capture initialize");

            UINT32 max_frames = 0;
            com_check(client->GetBufferSize(&max_frames), "capture buffer size");
            std::vector<StereoFrame> scratch(std::max<UINT32>(max_frames, 4800));

            com_check(client->GetService(__uuidof(IAudioCaptureClient),
                                         reinterpret_cast<void**>(&capture)),
                      "capture service");
            event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            com_check(client->SetEventHandle(event), "capture event");
            com_check(client->Start(), "capture start");

            capture_sample_rate_.store(static_cast<float>(mix_format->nSamplesPerSec),
                                       std::memory_order_relaxed);
            const SampleFormatKind fmt_kind = detect_sample_format(mix_format);
            if (fmt_kind == SampleFormatKind::Unsupported) {
                throw std::runtime_error("Unsupported capture mix format");
            }

            while (!stop_requested_.load(std::memory_order_acquire)) {
                const DWORD wait_res = WaitForSingleObject(event, 50);
                if (wait_res != WAIT_OBJECT_0) continue;

                UINT32 packet_frames = 0;
                com_check(capture->GetNextPacketSize(&packet_frames), "capture packet size");
                while (packet_frames > 0) {
                    BYTE* data = nullptr;
                    UINT32 frames = 0;
                    DWORD flags = 0;
                    com_check(capture->GetBuffer(&data, &frames, &flags, nullptr, nullptr),
                              "capture buffer");
                    if (frames > 0) {
                        const UINT32 safe_frames = std::min<UINT32>(frames, static_cast<UINT32>(scratch.size()));
                        if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data == nullptr) {
                            std::fill_n(scratch.begin(), safe_frames, StereoFrame{});
                        } else if (fmt_kind == SampleFormatKind::Float32) {
                            const float* samples = reinterpret_cast<const float*>(data);
                            for (UINT32 i = 0; i < safe_frames; ++i) {
                                scratch[i].left = samples[i * mix_format->nChannels];
                                scratch[i].right = mix_format->nChannels > 1
                                    ? samples[i * mix_format->nChannels + 1]
                                    : scratch[i].left;
                            }
                        } else if (fmt_kind == SampleFormatKind::Pcm16) {
                            const std::int16_t* samples = reinterpret_cast<const std::int16_t*>(data);
                            for (UINT32 i = 0; i < safe_frames; ++i) {
                                scratch[i].left = samples[i * mix_format->nChannels] / 32768.0F;
                                scratch[i].right = mix_format->nChannels > 1
                                    ? samples[i * mix_format->nChannels + 1] / 32768.0F
                                    : scratch[i].left;
                            }
                        } else {
                            const std::int32_t* samples = reinterpret_cast<const std::int32_t*>(data);
                            for (UINT32 i = 0; i < safe_frames; ++i) {
                                scratch[i].left = static_cast<float>(samples[i * mix_format->nChannels]) / 2147483648.0F;
                                scratch[i].right = mix_format->nChannels > 1
                                    ? static_cast<float>(samples[i * mix_format->nChannels + 1]) / 2147483648.0F
                                    : scratch[i].left;
                            }
                        }
                        if (!ring_.push(scratch.data(), safe_frames)) {
                            overruns_.fetch_add(1, std::memory_order_relaxed);
                        }
                        ring_fill_frames_.store(static_cast<float>(ring_.readable()),
                                                std::memory_order_relaxed);
                    }
                    capture->ReleaseBuffer(frames);
                    com_check(capture->GetNextPacketSize(&packet_frames), "capture next packet");
                }
            }
            client->Stop();
        } catch (const DeviceInvalidatedError&) {
            recoveries_.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        } catch (const std::exception& ex) {
            set_last_error(ex.what());
            running_.store(false, std::memory_order_release);
            stop_requested_.store(true, std::memory_order_release);
        } catch (...) {
            set_last_error("Unknown capture error");
            running_.store(false, std::memory_order_release);
            stop_requested_.store(true, std::memory_order_release);
        }

        if (mix_format != nullptr) CoTaskMemFree(mix_format);
        if (event != nullptr) CloseHandle(event);
        if (capture != nullptr) capture->Release();
        if (client != nullptr) client->Release();
        if (capture_device != nullptr) capture_device->Release();
        if (enumerator != nullptr) enumerator->Release();
    }

    if (task != nullptr) AvRevertMmThreadCharacteristics(task);
}

void WasapiRouter::run_render() {
    ComScope com;
    if (!com.ok()) {
        set_last_error("Render thread COM initialization failed");
        return;
    }

    DWORD task_index = 0;
    HANDLE task = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_index);

    while (!stop_requested_.load(std::memory_order_acquire)) {
        IMMDeviceEnumerator* enumerator = nullptr;
        IMMDevice* render_device = nullptr;
        IAudioClient* client = nullptr;
        IAudioRenderClient* render = nullptr;
        IAudioClock* clock = nullptr;
        HANDLE event = nullptr;
        WAVEFORMATEX* mix_format = nullptr;

        try {
            enumerator = create_enumerator();
            if (render_device_id_.empty()) {
                com_check(enumerator->GetDefaultAudioEndpoint(eRender, eMultimedia, &render_device),
                          "render default endpoint");
            } else {
                com_check(enumerator->GetDevice(render_device_id_.c_str(), &render_device),
                          "render selected endpoint");
            }
            com_check(render_device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                              reinterpret_cast<void**>(&client)),
                      "render activate");

            com_check(client->GetMixFormat(&mix_format), "render format");
            const REFERENCE_TIME buffer_duration = 10000LL * 20;
            com_check(client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                                         buffer_duration, 0, mix_format, nullptr),
                      "render initialize");
            com_check(client->GetService(__uuidof(IAudioRenderClient),
                                         reinterpret_cast<void**>(&render)),
                      "render service");
            com_check(client->GetService(__uuidof(IAudioClock),
                                         reinterpret_cast<void**>(&clock)),
                      "render clock");
            event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            com_check(client->SetEventHandle(event), "render event");

            UINT32 available = 0;
            com_check(client->GetBufferSize(&available), "render buffer size");
            const float render_rate = static_cast<float>(mix_format->nSamplesPerSec);
            render_sample_rate_.store(render_rate, std::memory_order_relaxed);

            const SampleFormatKind fmt_kind = detect_sample_format(mix_format);
            if (fmt_kind == SampleFormatKind::Unsupported) {
                throw std::runtime_error("Unsupported render mix format");
            }

            // Preallocate all audio-thread buffers before Start() (zero allocations in callback loop)
            const std::size_t max_frames = std::max<std::size_t>(available, 4800);
            std::vector<StereoFrame> raw_ring_scratch(max_frames * 2);
            std::vector<StereoFrame> resampled_input(max_frames);
            std::vector<StereoFrame> processed_output(max_frames);

            const float target_fill = render_rate * 0.020F;
            PiDriftController drift_ctrl(target_fill, 0.00004F, 0.000001F);
            AdaptiveResampler resampler;
            std::size_t raw_buffered = 0;

            DspEngine dsp(render_rate,
                          static_cast<ListeningMode>(listening_mode_.load(std::memory_order_relaxed)));
            ListeningMode current_mode =
                static_cast<ListeningMode>(listening_mode_.load(std::memory_order_relaxed));

            REFERENCE_TIME hw_latency_100ns = 0;
            float hw_latency_ms = 10.0F;
            if (SUCCEEDED(client->GetStreamLatency(&hw_latency_100ns)) && hw_latency_100ns > 0) {
                hw_latency_ms = static_cast<float>(hw_latency_100ns) / 10000.0F;
            }
            estimated_latency_ms_.store(hw_latency_ms + dsp.settings().limiter_lookahead_ms,
                                        std::memory_order_relaxed);

            com_check(client->Start(), "render start");

            while (!stop_requested_.load(std::memory_order_acquire)) {
                if (WaitForSingleObject(event, 50) != WAIT_OBJECT_0) continue;

                UINT32 padding = 0;
                com_check(client->GetCurrentPadding(&padding), "render padding");
                const UINT32 frames_needed = available > padding ? available - padding : 0;
                if (frames_needed == 0 || frames_needed > max_frames) continue;

                ListeningMode next_mode =
                    static_cast<ListeningMode>(listening_mode_.load(std::memory_order_relaxed));
                if (next_mode != current_mode) {
                    dsp.set_mode(next_mode);
                    current_mode = next_mode;
                }

                const float cap_rate = std::max(capture_sample_rate_.load(std::memory_order_relaxed), 8000.0F);
                const float drift = drift_ctrl.update(ring_.readable() + raw_buffered);
                drift_ratio_.store(drift, std::memory_order_relaxed);
                const double step_ratio = (static_cast<double>(cap_rate) / static_cast<double>(render_rate))
                    * static_cast<double>(drift);

                // Top up raw_ring_scratch without heap allocation
                const std::size_t space = raw_ring_scratch.size() - raw_buffered;
                const std::size_t to_pop = std::min(space, ring_.readable());
                if (to_pop > 0) {
                    ring_.pop(raw_ring_scratch.data() + raw_buffered, to_pop);
                    raw_buffered += to_pop;
                }

                const auto rs = resampler.process(
                    raw_ring_scratch.data(),
                    raw_buffered,
                    resampled_input.data(),
                    frames_needed,
                    step_ratio);
                if (rs.consumed > 0) {
                    const std::size_t rem = raw_buffered - rs.consumed;
                    if (rem > 0) {
                        std::memmove(raw_ring_scratch.data(),
                                     raw_ring_scratch.data() + rs.consumed,
                                     rem * sizeof(StereoFrame));
                    }
                    raw_buffered = rem;
                }

                if (rs.produced < frames_needed) {
                    underruns_.fetch_add(1, std::memory_order_relaxed);
                    std::fill(resampled_input.begin() + static_cast<std::ptrdiff_t>(rs.produced),
                              resampled_input.begin() + static_cast<std::ptrdiff_t>(frames_needed),
                              StereoFrame{});
                }

                ring_fill_frames_.store(static_cast<float>(ring_.readable()), std::memory_order_relaxed);
                const float ring_ms = (static_cast<float>(ring_.readable() + raw_buffered) / render_rate) * 1000.0F;
                const float dsp_ms = bypass_.load(std::memory_order_relaxed) ? 0.0F : dsp.settings().limiter_lookahead_ms;
                estimated_latency_ms_.store(hw_latency_ms + ring_ms + dsp_ms, std::memory_order_relaxed);

                const std::span<const StereoFrame> in_span(resampled_input.data(), frames_needed);
                const std::span<StereoFrame> out_span(processed_output.data(), frames_needed);
                if (bypass_.load(std::memory_order_relaxed)) {
                    std::copy(in_span.begin(), in_span.end(), out_span.begin());
                } else {
                    dsp.process(in_span, out_span);
                }

                BYTE* data = nullptr;
                com_check(render->GetBuffer(frames_needed, &data), "render get buffer");
                if (fmt_kind == SampleFormatKind::Float32) {
                    float* samples = reinterpret_cast<float*>(data);
                    for (UINT32 i = 0; i < frames_needed; ++i) {
                        samples[i * mix_format->nChannels] = std::clamp(processed_output[i].left, -1.0F, 1.0F);
                        if (mix_format->nChannels > 1) {
                            samples[i * mix_format->nChannels + 1] = std::clamp(processed_output[i].right, -1.0F, 1.0F);
                        }
                    }
                } else if (fmt_kind == SampleFormatKind::Pcm16) {
                    std::int16_t* samples = reinterpret_cast<std::int16_t*>(data);
                    for (UINT32 i = 0; i < frames_needed; ++i) {
                        samples[i * mix_format->nChannels] =
                            static_cast<std::int16_t>(std::clamp(processed_output[i].left, -1.0F, 1.0F) * 32767.0F);
                        if (mix_format->nChannels > 1) {
                            samples[i * mix_format->nChannels + 1] =
                                static_cast<std::int16_t>(std::clamp(processed_output[i].right, -1.0F, 1.0F) * 32767.0F);
                        }
                    }
                } else {
                    std::int32_t* samples = reinterpret_cast<std::int32_t*>(data);
                    for (UINT32 i = 0; i < frames_needed; ++i) {
                        samples[i * mix_format->nChannels] =
                            static_cast<std::int32_t>(std::clamp(processed_output[i].left, -1.0F, 1.0F) * 2147483647.0F);
                        if (mix_format->nChannels > 1) {
                            samples[i * mix_format->nChannels + 1] =
                                static_cast<std::int32_t>(std::clamp(processed_output[i].right, -1.0F, 1.0F) * 2147483647.0F);
                        }
                    }
                }
                render->ReleaseBuffer(frames_needed, 0);
            }
            client->Stop();
        } catch (const DeviceInvalidatedError&) {
            recoveries_.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        } catch (const std::exception& ex) {
            set_last_error(ex.what());
            running_.store(false, std::memory_order_release);
            stop_requested_.store(true, std::memory_order_release);
        } catch (...) {
            set_last_error("Unknown render error");
            running_.store(false, std::memory_order_release);
            stop_requested_.store(true, std::memory_order_release);
        }

        if (mix_format != nullptr) CoTaskMemFree(mix_format);
        if (event != nullptr) CloseHandle(event);
        if (clock != nullptr) clock->Release();
        if (render != nullptr) render->Release();
        if (client != nullptr) client->Release();
        if (render_device != nullptr) render_device->Release();
        if (enumerator != nullptr) enumerator->Release();
    }

    if (task != nullptr) AvRevertMmThreadCharacteristics(task);
}

#else

std::vector<AudioEndpoint> WasapiRouter::enumerate_render_devices() { return {}; }
std::vector<AudioEndpoint> WasapiRouter::enumerate_capture_devices() { return {}; }
std::wstring WasapiRouter::default_render_device() { return {}; }
bool WasapiRouter::start(ListeningMode, const std::wstring&, CaptureSourceMode, const std::wstring&) { return false; }
void WasapiRouter::stop() noexcept {}
void WasapiRouter::run_controlled_source() {}
void WasapiRouter::run_capture() {}
void WasapiRouter::run_render() {}

#endif

}  // namespace clearvoice
