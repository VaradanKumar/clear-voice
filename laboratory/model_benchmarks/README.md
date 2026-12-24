# Model Benchmarks

`evaluate_models.py` benchmarks registered separators against `dsp_baseline` on the ten synthetic scenarios. It records separation quality proxies, leakage, dialogue confidence, CPU/RAM use, real-time factor, and peak safety.

Run it with:

```powershell
.\.venv\Scripts\python.exe laboratory\model_benchmarks\evaluate_models.py
```

The harness may evaluate locally present adapters, but a successful benchmark does **not** approve a model for product use. See `docs/MODEL_LICENSES.md`: every checkpoint must have a pinned source release, SHA-256, explicit redistribution terms, and documented training-data provenance before it can be bundled or selected for the native engine.
