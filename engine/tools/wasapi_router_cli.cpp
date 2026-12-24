#include "clearvoice/wasapi_router.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

namespace {

clearvoice::ListeningMode parse_mode(const std::string& arg) {
    if (arg == "dialogue_boost") return clearvoice::ListeningMode::DialogueBoost;
    if (arg == "cinema") return clearvoice::ListeningMode::Cinema;
    if (arg == "night") return clearvoice::ListeningMode::Night;
    if (arg == "volume_leveler") return clearvoice::ListeningMode::VolumeLeveler;
    return clearvoice::ListeningMode::SmartBalance;
}

clearvoice::CaptureSourceMode parse_source(const std::string& arg) {
    if (arg == "capture") return clearvoice::CaptureSourceMode::CaptureDevice;
    if (arg == "loopback") return clearvoice::CaptureSourceMode::LoopbackDevice;
    return clearvoice::CaptureSourceMode::ControlledTestTone;
}

}  // namespace

int main(int argc, char** argv) {
    clearvoice::WasapiRouter router;
    bool list_only = false;
    int seconds = 2;
    clearvoice::ListeningMode mode = clearvoice::ListeningMode::SmartBalance;
    clearvoice::CaptureSourceMode source = clearvoice::CaptureSourceMode::ControlledTestTone;
    int render_index = -1;
    int capture_index = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--list") {
            list_only = true;
        } else if (arg == "--seconds" && i + 1 < argc) {
            seconds = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = parse_mode(argv[++i]);
        } else if (arg == "--source" && i + 1 < argc) {
            source = parse_source(argv[++i]);
        } else if (arg == "--render-index" && i + 1 < argc) {
            render_index = std::atoi(argv[++i]);
        } else if (arg == "--capture-index" && i + 1 < argc) {
            capture_index = std::atoi(argv[++i]);
        }
    }

    const auto renders = router.enumerate_render_devices();
    const auto captures = router.enumerate_capture_devices();
    if (list_only) {
        std::wcout << L"Render devices (" << renders.size() << L"):\n";
        for (std::size_t i = 0; i < renders.size(); ++i) {
            std::wcout << L"  [" << i << L"] " << renders[i].name << L" (" << renders[i].id << L")\n";
        }
        std::wcout << L"Capture devices (" << captures.size() << L"):\n";
        for (std::size_t i = 0; i < captures.size(); ++i) {
            std::wcout << L"  [" << i << L"] " << captures[i].name << L" (" << captures[i].id << L")\n";
        }
        return 0;
    }

    if (renders.empty()) {
        std::cerr << "No active WASAPI render devices available.\n";
        return 1;
    }

    if (render_index >= static_cast<int>(renders.size())) {
        std::cerr << "Invalid --render-index; use --list to view endpoints.\n";
        return 1;
    }
    const bool capture_index_is_loopback_endpoint =
        source == clearvoice::CaptureSourceMode::LoopbackDevice;
    const int capture_endpoint_count =
        capture_index_is_loopback_endpoint
            ? static_cast<int>(renders.size())
            : static_cast<int>(captures.size());
    if (capture_index >= capture_endpoint_count) {
        std::cerr << "Invalid --capture-index; use --list to view endpoints.\n";
        return 1;
    }
    const std::wstring render_id = render_index >= 0 ? renders[static_cast<std::size_t>(render_index)].id : L"";
    const std::wstring capture_id =
        capture_index >= 0
            ? (capture_index_is_loopback_endpoint
                   ? renders[static_cast<std::size_t>(capture_index)].id
                   : captures[static_cast<std::size_t>(capture_index)].id)
            : L"";
    if (!router.start(mode, render_id, source, capture_id)) {
        std::cerr << "Failed to start WASAPI router: " << router.last_error() << "\n";
        return 1;
    }

    for (int s = 0; s < seconds; ++s) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const auto st = router.status();
        std::cout << "t=" << (s + 1) << "s running=" << st.running
                  << " cap_sr=" << st.capture_sample_rate
                  << " ren_sr=" << st.render_sample_rate
                  << " latency_ms=" << st.estimated_latency_ms
                  << " ring_fill=" << st.ring_fill_frames << "/" << st.ring_capacity_frames
                  << " drift=" << st.drift_ratio
                  << " underruns=" << st.underruns
                  << " overruns=" << st.overruns
                  << " recoveries=" << st.recoveries << "\n";
    }

    router.stop();
    if (!router.last_error().empty()) {
        std::cerr << "Router error: " << router.last_error() << "\n";
        return 1;
    }
    return 0;
}
