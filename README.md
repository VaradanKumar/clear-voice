# ClearVoice

**ClearVoice** is a local-first, open-source Windows desktop audio enhancement project designed for movies and video playback.

> **Current Status — Milestones 1–3 in Progress**
> The offline WAV laboratory, 5 mode profiles, synthetic test suite, model evaluation, and native C++ DSP stages are implemented. Real-audio objective rendering and reports are complete, but human listening validation remains pending. The native engine includes dialogue enhancement, adaptive attenuation, loudness gain, true-peak control, and a sidechain/fallback interface. The native ONNX model worker is model-gated; WASAPI routing, the virtual audio driver, and the WPF UI are not yet implemented.

## What Problem ClearVoice Solves

Movie soundtracks frequently bury dialogue under loud music, explosions, and environmental sound effects, forcing listeners to constantly ride the volume control. ClearVoice aims to:

- Improve dialogue intelligibility without making voices sound artificial or metallic.
- Smoothly attenuate competing music and action effects *only* when dialogue needs room, using asymmetric attack/hold/release envelopes to avoid pumping.
- Tame sudden explosions, gunfire, and loud transitions—even when no dialogue is present—with lookahead true-peak limiting and loudness control.
- Preserve stereo imaging and the natural character of the soundtrack.
- Run 100% locally with no cloud services or telemetry.

## Project Structure

```text
ClearVoice/
  app/                # Planned C# WPF UI, settings, system tray (Milestone 6)
  engine/             # C++20 real-time DSP & WASAPI engine (Milestones 2–4)
  ai/                 # Planned ONNX Runtime / model interface (Milestone 3)
  driver/             # Original KMDF/WaveRT source scaffold (Milestone 5)
  laboratory/
    audio_lab/        # Milestone 1: Python offline DSP pipeline, GUI & CLI lab
    model_benchmarks/ # Milestone 3 model benchmark scripts
    sample_audio/     # Synthetic MIT/CC0 10-scenario WAV fixtures (generated)
    evaluation_reports/
  tests/
    unit/             # DSP stage and profile unit tests
    integration/      # End-to-end WAV lab pipeline tests
    audio_quality/    # 10-scenario audio quality & invariant verification
  docs/               # Architecture, roadmap, build, licensing & milestone docs
```

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full refined milestone plan and **What To Do Next** checklist, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the causal multiband DSP and process-isolation design.

Use [the real-audio evaluation guide](docs/REAL_AUDIO_EVALUATION.md) to create blind A/B/C listening packages before treating the laboratory baseline as proven audio-quality improvement.

The current neural-model decision is recorded in [MODEL_EVALUATION_DECISION.md](docs/MODEL_EVALUATION_DECISION.md): no model is approved for product use or bundling yet.

## Milestone 1 Quick Start (Offline Audio Laboratory)

### Requirements
- Windows 11 x64
- Python 3.11+ (verified on Python 3.13.7 in local `.venv`)

### Setup & Run Tests
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pytest.exe
```

### Generate the 10 Test Fixtures & Run Benchmark Report
```powershell
.\.venv\Scripts\python.exe -m laboratory.audio_lab.cli generate-fixtures
.\.venv\Scripts\python.exe -m laboratory.audio_lab.cli benchmark-suite
```

### Launch the Offline Audio Laboratory GUI
```powershell
.\.venv\Scripts\python.exe -m laboratory.audio_lab.gui
```

## Listening Modes (Shared Engine, Separate Profiles)

1. **Smart Balance (Default):** Lifts quiet dialogue, smoothly attenuates competing music/effects during speech, controls sudden peaks, preserves natural non-dialogue scenes.
2. **Dialogue Boost:** Prioritises speech intelligibility with stronger background attenuation during speech while keeping non-dialogue scenes intact.
3. **Cinema:** Preserves stereo spatial character and soundtrack dynamics with gentle dialogue clarity and peak protection.
4. **Night:** Strong dynamic-range compression and peak control for late-night low-volume listening.
5. **Volume Leveler:** Consistent overall loudness across quiet and loud scenes without aggressive dialogue-dependent ducking.

## License

Licensed under the [MIT License](LICENSE). See [docs/LICENSE_AUDIT.md](docs/LICENSE_AUDIT.md) and [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) for dependency tracking.
