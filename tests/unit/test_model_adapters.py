"""Tests for Milestone 2 AI model adapters (DeepFilterNet3 and GTCRN ONNX)."""

import numpy as np
import pytest

from laboratory.audio_lab.fixtures import generate_fixture
from laboratory.audio_lab.pipeline import ClearVoiceEngine
from laboratory.audio_lab.separator import ModelTestRegistry


@pytest.mark.parametrize("separator_id", ["deepfilternet3", "gtcrn_onnx"])
def test_ai_model_adapters_conserve_energy_and_preserve_panning(separator_id: str) -> None:
    registry = ModelTestRegistry(include_optional=True)
    if separator_id not in registry.list_ids():
        pytest.skip(f"Optional model '{separator_id}' not installed locally")

    fx = generate_fixture("09_stereo_dialogue_and_panning")
    sep = registry.get(separator_id)
    res = sep.separate(fx.mix)

    reconstructed = res.dialogue + res.music + res.effects
    assert np.max(np.abs(reconstructed - fx.mix.samples)) < 1e-10
    assert np.all((res.dialogue_confidence >= 0.0) & (res.dialogue_confidence <= 1.0))

    # Left-to-right panning preserved cleanly inside full pipeline
    engine = ClearVoiceEngine(separator=sep)
    pipe_res = engine.process(fx.mix, mode_id="smart_balance")
    out = pipe_res.output_audio.samples
    n = out.shape[0]
    assert np.sum(out[: n // 4, 0] ** 2) > np.sum(out[: n // 4, 1] ** 2)
    assert np.sum(out[(3 * n) // 4 :, 1] ** 2) > np.sum(out[(3 * n) // 4 :, 0] ** 2)
    assert pipe_res.output_metrics.clipped_samples == 0
    assert pipe_res.output_metrics.true_peak_dbtp <= -0.95
