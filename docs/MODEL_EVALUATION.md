# Model Evaluation Plan (Milestone 3)

## Interchangeable Separation Interface

ClearVoice defines an abstract `SourceSeparator` interface returning three stems (`dialogue`, `music`, `effects`) plus per-frame confidence metadata. In Milestone 1, `DspBaselineSeparator` provides a deterministic, zero-ML reference implementation so the laboratory and 9-stage pipeline can be validated immediately.

## Candidate Models to Benchmark in Milestone 3

| Candidate | Target Role | License / Provenance Status | Notes |
| --- | --- | --- | --- |
| `dsp_baseline` | 3-stem DSP baseline | Approved | Implemented reference; exact energy conservation |
| `mrx` | Offline/chunked 3-stem (D/M/E) benchmark | Pending audit | Must verify implementation, checkpoint terms, and training provenance before download or bundling |
| `gtcrn_onnx` | Lightweight speech cleanup sidechain | Evaluation only | Official code is MIT, but the local ONNX export has unrecorded checkpoint provenance; speech enhancement only, not a full movie 3-stem separator |
| `deepfilternet3` | Streaming speech enhancement sidechain | Evaluation only | Official code is MIT/Apache-2.0; the locally installed model's binary-weight redistribution terms are not pinned; not a full movie 3-stem separator |
| `rnnoise` | Lightweight noise suppression | Pending audit | BSD-3-Clause code; speech noise cleanup only, not 3-stem music/SFX separation |

## Required Evaluation Metrics

Every candidate must be benchmarked on laptop CPU (`i7-1360P`, no discrete NVIDIA GPU required) across:
- Dialogue intelligibility
- Music leakage into dialogue
- Effects leakage into dialogue
- Dialogue distortion (especially overlapping explosions/music)
- Stereo quality preservation
- CPU consumption & RAM consumption
- Processing speed, lookahead/latency, and Real-Time Factor (RTF)
