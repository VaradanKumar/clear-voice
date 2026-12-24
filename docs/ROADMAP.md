# ClearVoice Roadmap & Next Steps

## Refined Execution Order

To avoid rewriting C++ DSP code after evaluating AI models—and to keep sound quality proven before touching kernel drivers—ClearVoice follows this refined sequence:

1. **Milestone 1 — Offline Audio Laboratory & Causal Multiband DSP (Complete)**
   - Python/NumPy/SciPy 9-stage shared engine, 5 mode profiles, 3-band LR4 DRC, causal sliding-window loudness AGC, lookahead true-peak limiter, 10 synthetic WAV scenarios, live A/B playback GUI, CLI, and automated `pytest` suite.
2. **Milestone 1.5 — Real Film Listening & Tuning (Objective Audit Recorded; Human Listening Pending)**
   - Audition the lab GUI on real Creative Commons / open-license film clips (e.g., Blender Open Movies like *Sintel* or *Tears of Steel* exported to stereo WAV) using blind A/B listening.
   - Fine-tune `smart_balance`, `dialogue_boost`, `cinema`, `night`, and `volume_leveler` attack/hold/release and EQ profiles based on real reverb and overlapping speech/action.
3. **Milestone 2 — AI Model Evaluation in Python Lab (Before C++ Port)**
   - Benchmark lightweight causal speech-confidence/enhancement models (`GTCRN`, `DeepFilterNet3`, `RNNoise`) and offline 3-stem reference (`MRX`) inside `laboratory/model_benchmarks/`.
   - **Rule:** Check implementation + weights + dataset licenses before downloading or bundling any checkpoint. Prefer a tiny causal per-band confidence/mask estimator (< 5% laptop CPU, < 25–35 ms total latency) driving deterministic DSP over heavy raw stem replacement.
   - **Current decision:** the local DeepFilterNet3 and GTCRN adapters remain evaluation-only. No neural asset passed both the provenance and product-CPU gates; port the deterministic DSP only. See `MODEL_EVALUATION_DECISION.md`.
4. **Milestone 3 — Native C++20 Audio Engine & Sidechain Interface (`engine/`, `ai/`)**
   - Native LR4 crossover and three-band compression are implemented.
   - Native dialogue enhancement, adaptive attenuation, loudness gain, true-peak control, and fallback sidechain processing are implemented.
   - The native ONNX Runtime worker remains model-gated until native CPU and provenance benchmarks pass.
5. **Milestone 4 — Real-Time WASAPI & Drift Compensation**
   - User-mode WASAPI capture/render, loopback/tone sources, ring buffering, MMCSS scheduling, adaptive resampling, and recovery counters are implemented.
   - **Status: implementation complete; hardware sign-off remains.** A 10-second Realtek tone check showed about 199–220 ms estimated latency (target: 25–35 ms) and two underruns. Resolve latency and complete hot-plug, lip-sync, and two-hour stability validation before sign-off.
6. **Milestone 5 — Virtual Audio Driver (`driver/`)**
   - Implement the pure-transport WaveRT paired playback/capture driver (MS-PL SYSVAD studied as reference only—never copied directly without license clearance). Keep all DSP/AI in user mode. Never auto-install or enable test-signing without explicit approval.
   - **Status: not complete.** Original KMDF lifecycle and INF scaffold compile as an unsigned x64 package, and Inf2Cat signability/catalog generation pass. Full PortCls/WaveRT paired endpoints, signed release, installation, and hardware validation remain.
7. **Milestone 6 — Headless Engine Service + C# WPF Controller & Tray (`app/`)**
   - Connect the standalone C++20 engine service to the C# WPF UI via a Named Pipe + shared telemetry struct.
   - Include a **global bypass hotkey + quick system-tray toggle** so users can disable ClearVoice in one click when switching to music or competitive games.
   - If the controller changes the Windows default playback device, save and restore the user's previous choice on bypass, shutdown, and recovery.
   - Optionally provide a local-file / player-bridge mode so testers can evaluate alpha builds without waiting for production kernel signing.
8. **Milestone 7 — Product Testing**
   - Multi-device validation (Realtek speakers, USB DAC, Bluetooth, HDMI), real video A/V lip-sync checks, 2+ hour drift/stability tests, and device-disconnect recovery.
9. **Milestone 8 — Installer & Signed Release**
   - Acquire EV Code Signing Certificate + Microsoft Partner Center Hardware Dev Center attestation/WHQL signing for the frozen `VirtualAudioDevice` driver package.
10. **v1.1 Fast-Follow — 5.1 / 7.1 Center-Channel Processing**
    - Add multichannel virtual endpoint support that boosts/cleans the dedicated studio Center (`C`) channel prior to stereo downmix.

---

## What To Do Next (Action Checklist)

### Step A — Listen & Validate Audio Quality Now (No Extra Tools Needed)
1. Launch the Offline Audio Laboratory:
   ```powershell
   .\.venv\Scripts\python.exe -m laboratory.audio_lab.gui
   ```
2. Load fixtures from `laboratory/sample_audio/` and also test 2–3 real movie dialogue/action WAV clips via **Import WAV...** using **Live A/B Toggle**.
3. Note any artifacts (pumping, harshness, quiet whispers, explosion recovery speed) so we can refine `profiles.py` while it is still instant to iterate in Python.

### Step B — Prepare Environment for C++20 & WASAPI (Before Milestone 3/4)
Your machine currently has Python 3.13.7, Git, and .NET SDK, and does **not** yet have C++ build tools. Install:
- **Visual Studio 2022** (*Desktop development with C++* workload + *.NET desktop development* for later WPF UI)
- **CMake** (>= 3.24)
- **Windows 11 SDK** (provides `Audioclient.h` / WASAPI headers)
- *(Later at Milestone 5 only)* **Windows Driver Kit (WDK)** matching your installed Windows SDK.

### Step C — Choose Your Next Coding Milestone
Once you finish A/B listening on real WAV clips, choose either:
- **Model Evaluation (`laboratory/model_benchmarks/`):** Audit licenses and benchmark lightweight speech-mask / enhancement candidates against our `dsp_baseline` in the Python lab, **or**
- **C++20 DSP Engine (`engine/`):** Once VS 2022 + CMake + Windows SDK are installed, start porting the verified 9-stage pipeline to C++20.
