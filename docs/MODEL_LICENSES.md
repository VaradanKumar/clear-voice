# Model Licenses and Provenance Gate

No neural checkpoint is approved for bundling, redistribution, or the native engine until its exact release, SHA-256, weight terms, and training-data provenance are recorded here. A local package or a passing benchmark is evaluation evidence only.

| Model ID | Code terms verified | Local asset audit | Training-data provenance | Approval status |
| --- | --- | --- | --- | --- |
| `dsp_baseline` | MIT (ClearVoice original) | Deterministic; no weights | N/A | **Approved** |
| `deepfilternet3` | Official project: MIT OR Apache-2.0 for code **and model weights** | `DeepFilterNet3_onnx.tar.gz`, 7,983,136 bytes, SHA-256 `C94D91F70911001C946E0FABB4AA9ADC37045F45A03B56008CB0C8244CB63616`; package `deepfilternet-slim` 0.1.0 | Upstream documents generic speech/noise/RIR dataset classes, not a dataset-by-dataset manifest for this pretrained asset | **Approved for laboratory evaluation; product gate remains open** |
| `gtcrn_onnx` | Official GTCRN repository: MIT | `gtcrn_simple.onnx`, SHA-256 `B4718DF6228E7BDF1A8A435CF98F838636EB2FD331ACABF86BA87C5192EBCB87`; export source, upstream checkpoint release, and checkpoint terms are not recorded | Official project describes DNS3 and VCTK-DEMAND training variants, but this local export is not traceable to one | **Evaluation only; not approved to bundle** |
| `rnnoise` | BSD-3-Clause | No local checkpoint assessed | Not recorded for a selected asset | Pending audit |
| `mrx` | Pending primary-source confirmation | No local checkpoint assessed | Pending audit | Pending audit |

## Sources checked on 2026-12-02

- [GTCRN official MIT licence](https://github.com/Xiaobin-Rong/gtcrn/blob/main/LICENSE)
- [DeepFilterNet weight-licence clarification](https://github.com/Rikorose/DeepFilterNet/commit/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b)
- [DeepFilterNet slim package provenance](https://pypi.org/project/deepfilternet-slim/0.1.0/)
- [RNNoise official BSD licence](https://github.com/xiph/rnnoise/blob/master/COPYING)

Before product selection, preserve required notices, add a dataset-level provenance statement for the pretrained asset, and measure the approved asset in the native C++ runtime. The current DeepFilterNet asset identity is pinned in `laboratory/model_benchmarks/model_manifest.json`.
