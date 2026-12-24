# Windows Build Guide

## Current Build Scope

Milestone 1 builds and runs the **Python Offline Audio Laboratory** (`laboratory/audio_lab/`).

The first native DSP target is now present under `engine/`, but this machine does not yet have CMake or the MSVC C++ toolchain installed, so it has not been compiled locally.

### Observed Baseline Environment
- **OS:** Windows 11 Home (10.0.26300) x64
- **CPU:** 13th Gen Intel Core i7-1360P (12C / 16T)
- **RAM:** 15.7 GB
- **Python:** 3.13.7 (local `.venv`)
- **Git & .NET SDK:** Installed
- **Visual Studio 2022 / CMake / Windows SDK:** Installed
- **Windows Driver Kit (WDK):** Installed for SDK 10.0.26100
- **Visual Studio Community 2022:** Installed; native desktop workload completed
- **Kernel-mode platform toolset:** Not registered; the `.sys` build remains blocked

### Running Milestone 1
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\python.exe -m laboratory.audio_lab.gui
```

## Native Build Prerequisites (Milestones 2–6)

Before beginning Milestone 2+, install:
1. **Visual Studio 2022** with *Desktop development with C++* and *.NET desktop development* workloads.
2. **CMake** (>= 3.24).
3. **Windows 11 SDK** (for WASAPI `Audioclient.h` and MMCSS).
4. **Windows Driver Kit (WDK)** matching the Windows SDK (only required at Milestone 5).

After the C++ workload is available, build and test the deterministic DSP core:

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```
