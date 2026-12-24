# ClearVoice Audio Routing Architecture

> **Milestone 4 status:** event-driven WASAPI device enumeration and capture/render routing are implemented as user-mode source work. The virtual endpoint, paired WaveRT transport, and kernel driver remain Milestone 5.

## Intended Data Flow

```text
Windows Applications (Browsers, VLC, Media Players, Shared-Mode Audio)
  -> ClearVoice Virtual Speakers (WaveRT Render Endpoint)
  -> ClearVoice Virtual Audio Transport (Kernel Ring Buffer, Transport Only)
  -> ClearVoice Paired Capture Endpoint
  -> ClearVoice User-Mode Engine (WASAPI Capture -> DSP/AI -> WASAPI Render)
  -> Physical Speakers / Headphones (Selected by User)
```

## Key Engineering Requirements

1. **Kernel Transport Only:** No AI inference, floating-point DSP, or memory allocation in the driver; all processing happens in user mode.
2. **Async Clock-Drift Compensation:** Independent hardware clocks between the virtual transport and physical endpoints (USB DACs, Bluetooth, HDMI) require PI-controlled adaptive micro-resampling driven by ring-buffer fill level.
3. **Real-Time Safety:** Event-driven shared-mode WASAPI with MMCSS scheduling, SPSC lock-free ring buffers, no allocations/locks/I/O in the audio callback, and automatic DSP fallback if the AI worker thread misses a deadline.
4. **Failsafe Recovery:** Save and restore the user's original default Windows audio device on exit or crash, and expose an instant bypass path.
5. **Known Limitations:** Applications running in WASAPI exclusive mode bypass the Windows shared-mode mixer and virtual endpoint.

## Milestone 4 implementation status

Implemented in the native engine:

- Active render and capture endpoint enumeration
- Default and explicitly selected render endpoint activation
- Event-driven shared-mode WASAPI capture and render threads
- Stereo float32/16-bit format conversion
- SPSC ring-buffer transport
- Capture/render underrun and overrun counters
- MMCSS “Pro Audio” worker scheduling
- Runtime listening-mode updates
- Ring-fill PI drift-controller primitive
- Allocation-free WASAPI worker scratch buffers
- Controlled-tone, capture-device, and loopback-device routing modes
- Explicit render-device and capture-device selection
- Live CLI endpoint listing and run-status telemetry
- 44.1 kHz-to-48 kHz resampler coverage
- Capture/render device-invalidation recovery counters
- Stereo rendering initializes every device channel; unused channels are explicitly silent

Still required for full Milestone 4 sign-off:

- A hardware-backed capture-to-render stability run
- Physical hot-plug and endpoint-loss recovery
- Two-hour drift, latency, and stability benchmarks
- Capture-to-render lip-sync validation

Initial hardware evidence: a 10-second controlled-tone run on the active Realtek endpoint
reported 48 kHz capture/render, zero overruns, and two underruns. The router's estimated
latency varied from about 199 to 220 ms, well above the architecture target of 25–35 ms.
This smoke run is not a stability or lip-sync sign-off. Only one active render endpoint was
available, so cross-device and hot-plug validation remain outstanding. The router does not
change Windows default endpoints; default-device save/restore belongs to the Milestone 6
controller/service.
