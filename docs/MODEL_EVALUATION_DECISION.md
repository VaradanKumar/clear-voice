# Model Evaluation Decision

## Decision

**DeepFilterNet3 is selected as the laboratory reference model.** Keep `dsp_baseline` as the only product-eligible separator until DeepFilterNet's native CPU performance and dataset-level training provenance pass their gates.

## Evidence

The existing ten-scenario laboratory report compares the locally available candidates:

| Candidate | Mean separator RTF | Full-pipeline RTF | Lookahead | Mean dialogue SI-SDR | Music leakage | Effects leakage | CPU / single core |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dsp_baseline` | 0.090 | 0.285 | 21.3 ms | -17.16 dB | -4.78 dB | -4.02 dB | 89.2% |
| `deepfilternet3` | 0.270 | 0.461 | 30.0 ms | -10.02 dB | -6.20 dB | -8.09 dB | 90.1% |
| `gtcrn_onnx` | 0.185 | 0.374 | 32.0 ms | -10.93 dB | -6.49 dB | -8.74 dB | 177.0% |

DeepFilterNet3 is the stronger **laboratory quality candidate**: it has the best dialogue SI-SDR and its 30 ms lookahead fits the stated latency envelope. GTCRN is faster in the Python harness, but uses substantially more than one CPU core. DeepFilterNet's exact asset, source package, SHA-256, and explicit weight licence are now recorded in `laboratory/model_benchmarks/model_manifest.json`. Its native CPU cost and dataset-level training provenance still need verification before it can ship.

## Product Gate Result

- **Quality comparison:** DeepFilterNet3 leads the current synthetic benchmark.
- **Real-time proof:** not passed for a product implementation; Python CPU readings are not a native-engine measurement.
- **Licence/provenance:** DeepFilterNet weight licence and asset identity are passed for laboratory use; the pretrained asset lacks a dataset-level training manifest.
- **Release selection:** no model selected for release.

## Next Engineering Step

Proceed with the C++20 port of the deterministic DSP pipeline only. Maintain a sidechain interface so a later, approved model can be introduced without changing the audio-routing or driver architecture.
