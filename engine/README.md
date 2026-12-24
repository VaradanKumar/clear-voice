# Native C++20 Real-Time Audio Engine

The Milestone 3 native slice is implemented in `include/clearvoice/dsp_engine.h` and `src/dsp_engine.cpp`:

- allocation-free block processing for stereo float frames;
- causal LR4 splits at 180 Hz and 4.2 kHz;
- independent low/mid/high soft-knee compressors; and
- dialogue high-pass and presence processing;
- an external dialogue-confidence sidechain with a built-in spectral fallback;
- adaptive music/effects attenuation;
- causal block loudness gain;
- lookahead true-peak gain control and per-mode output ceiling;
- block-size streaming parity;
- sidechain and transient-ceiling unit coverage.

DeepFilterNet/ONNX remains an optional sidechain backend: no model is bundled or activated until native CPU and provenance gates pass. WASAPI capture/render routing, endpoint enumeration, ring buffering, and a PI drift primitive are implemented for Milestone 4 validation. Build with CMake:

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```
