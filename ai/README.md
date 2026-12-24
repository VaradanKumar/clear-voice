# AI Model Interface & ONNX Runtime Backend

The native DSP engine accepts an optional per-frame dialogue-confidence sidechain through
`DspEngine::process(..., dialogue_confidence)`. An empty confidence span uses a built-in
deterministic spectral fallback, so routing continues to work without an AI model.

This directory will hold the C++ ONNX Runtime model loader and native inference worker after
model licensing and native CPU benchmarks pass. DeepFilterNet3 and GTCRN remain
laboratory-evaluation candidates; no weight or ONNX runtime is bundled by default.
