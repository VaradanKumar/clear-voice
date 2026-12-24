# ClearVoice Architecture

## 1. High-Level Separation of Concerns

ClearVoice is strictly separated into four independent layers, with **process isolation** between the real-time engine and the UI:

1. **Offline Audio Laboratory (`laboratory/audio_lab/`) — Milestone 1 (Implemented)**
   - Python/NumPy/SciPy testbed for WAV I/O, metrics, DSP experimentation, synthetic 10-scenario fixtures, and blind/A-B playback comparison.
   - Mirrors the exact causal 9-stage signal flow planned for the C++20 engine so tuning insights transfer directly.
2. **Headless Real-Time Audio Engine Service (`engine/`) — C++20 (Planned)**
   - Runs as an independent background worker/service process so UI stalls, GC pauses, or UI restarts **never** interrupt movie playback.
   - Lock-free, allocation-free real-time path using event-driven shared-mode WASAPI, MMCSS scheduling, SPSC ring buffers, and PI-controlled adaptive drift-compensating resampling.
3. **Interchangeable AI Model Interface (`ai/`) — Worker Thread (Planned)**
   - Runs ONNX Runtime (and optional Windows ML) on a dedicated non-real-time worker thread separated from the WASAPI audio callback.
   - Uses a **confidence-mask / sidechain control design**: AI estimates speech presence or per-band ratios to guide deterministic multiband EQ and adaptive ducking, rather than replacing original audio with artifact-prone resynthesized stems. If inference misses its frame deadline, playback seamlessly falls back to the DSP-only path.
4. **Virtual Audio Transport (`driver/`) & Thin WPF Controller (`app/`) — (Planned)**
   - Minimal WaveRT paired playback/capture driver (transport only, zero DSP/AI in kernel mode).
   - C# WPF desktop UI + System Tray communicating with the C++ engine via a local **Named Pipe + shared-memory telemetry block** (mode, strength, output device, CPU, latency, global bypass hotkey).

## 2. Signal Processing Pipeline (9 Stages)

All five listening modes (`Smart Balance`, `Dialogue Boost`, `Cinema`, `Night`, `Volume Leveler`) share one engine parameterized by mode profiles:

1. **Input Format Conversion:** Normalize PCM/float input to internal stereo floating-point frames, preserving stereo width and panning.
2. **Audio Analysis:** Frame-level mid/side coherence, speech-formant dominance, syllabic modulation, spectral flatness, and transient/explosion flux detection.
3. **Dialogue / Music / Effects Separation:** Pluggable `SourceSeparator` interface returning `(dialogue, music, effects)` stems plus frame-level control signals. The Milestone 1 DSP baseline preserves exact energy conservation (`dialogue + music + effects == input`) so remixing introduces zero comb filtering or missing frequencies.
4. **Dialogue Intelligibility Enhancement:** Clean low-end rumble removal on the dialogue estimate, gentle speech-presence shelving (`2.5–4.5 kHz`), and noise-gated upward compression to lift quiet speech without squashing loud speech or boosting silence.
5. **Adaptive Music & Effects Management:** Smooth asymmetric attack/hold/release gain envelope driven by dialogue confidence, with hard attenuation floors (non-dialogue is never muted) and a `dry_safety_blend` guard when speech overlaps sudden explosions.
6. **3-Band Multiband Dynamic-Range Compression:** Causal 4th-order Linkwitz-Riley (`LR4`) crossover splitting `< 180 Hz` (sub/explosions), `180 Hz – 4.2 kHz` (dialogue/mid), and `> 4.2 kHz` (transients/air). Compressing sub-bass explosions independently prevents broadband pumping of concurrent dialogue.
7. **Causal Sliding-Window Loudness Control:** Strictly causal `1.8 s` K-weighted leaky loudness integrator gated above `-54 LUFS` with bounded makeup gain—behaves identically on live 2-hour movies without future-peeking or boosting background silence.
8. **True-Peak Limiting:** 4x oversampled lookahead true-peak limiter capping output strictly at or below `-1.0 dBTP` (`-1.5 dBTP` in Night mode).
9. **Output Format Conversion:** Convert back to target WAV PCM (16/24/32-bit) or float32 with zero sample clipping.

## 3. Real-Time Latency & Future 5.1 / 7.1 Budget

- **Engine Latency Budget:** Keep total buffering + lookahead + optional AI window strictly under **25–35 ms** so wired headphones remain lip-sync imperceptible and Bluetooth headphones (which already add 100–200 ms) stay acceptable.
- **v1.1 5.1 / 7.1 Center-Channel Fast Path:** v1 targets stereo playback. Once stereo is proven, supporting a 5.1/7.1 virtual endpoint unlocks direct enhancement of the studio-isolated **Center (`C`) channel** before stereo downmix—delivering cleaner dialogue separation than neural models at near-zero CPU cost.
