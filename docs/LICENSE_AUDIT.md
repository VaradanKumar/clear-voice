# License Audit

## Policy Summary

ClearVoice is licensed under the **MIT License**. Approved third-party dependencies are strictly restricted to:
- MIT
- Apache-2.0
- BSD-2-Clause / BSD-3-Clause
- ISC
- CC0 / Public Domain

Prohibited: GPL, AGPL, commercial-only, non-commercial, research-only weights/datasets, or unverified copyleft code.

## Milestone 1 Audit Status

| Component | Source / Package | License | Status | Notes |
| --- | --- | --- | --- | --- |
| ClearVoice Core & Lab | Original (`laboratory/audio_lab/`) | MIT | Approved | Independent original implementation |
| Synthetic Test Audio | Generated (`fixtures.py`) | MIT / CC0 | Approved | Procedural NumPy/SciPy synthesis; no copyrighted movie audio |
| Python Standard Library (`wave`, `tkinter`, `json`, `argparse`) | Python 3.13 | PSF-2.0 | Approved | Standard runtime |
| `numpy` | PyPI | BSD-3-Clause | Approved | Verified permissive license |
| `scipy` | PyPI | BSD-3-Clause | Approved | Verified permissive license |
| `sounddevice` | PyPI | MIT | Approved | Bundles PortAudio (MIT) on Windows |
| `pytest` | PyPI | MIT | Approved | Dev/test runner |
| `SYSVAD` (Reference only) | Microsoft Windows Driver Samples | MS-PL | **Hold / Do Not Copy** | Reference study only until explicit MS-PL review |
| Candidate ML Checkpoints | MRX / GTCRN / DeepFilterNet3 / RNNoise | Pending | **Not Bundled** | Audited individually before Milestone 3 integration |
