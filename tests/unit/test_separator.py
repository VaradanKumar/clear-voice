"""Unit tests for the interchangeable SourceSeparator interface and DSP baseline."""

import numpy as np

from laboratory.audio_lab.pipeline import ClearVoiceEngine
from laboratory.audio_lab.separator import DspBaselineSeparator, ModelTestRegistry, SourceSeparator
from laboratory.audio_lab.types import AudioBuffer, SeparationResult


class _DummyCustomSeparator(SourceSeparator):
    separator_id = "dummy_test"
    display_name = "Dummy Test Separator"

    def separate(self, audio: AudioBuffer) -> SeparationResult:
        n = audio.num_frames
        return SeparationResult(
            dialogue=audio.samples * 0.5,
            music=audio.samples * 0.3,
            effects=audio.samples * 0.2,
            dialogue_confidence=np.full((n,), 0.6, dtype=np.float64),
            transient_risk=np.zeros((n,), dtype=np.float64),
            separator_id=self.separator_id,
        )


def test_dsp_baseline_conserves_energy_and_preserves_panning() -> None:
    sr = 48000
    n = 2 * sr
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Speech-like harmonic signal panned strongly to left channel (0.85 L, 0.15 R)
    speech_mono = (
        0.3 * np.sin(2 * np.pi * 180 * t)
        + 0.25 * np.sin(2 * np.pi * 540 * t)
        + 0.15 * np.sin(2 * np.pi * 1620 * t)
    ) * np.maximum(0.0, np.sin(2 * np.pi * 4.0 * t))
    stereo = np.column_stack((0.85 * speech_mono, 0.15 * speech_mono))
    buf = AudioBuffer(samples=stereo, sample_rate=sr)

    sep = DspBaselineSeparator()
    res = sep.separate(buf)

    reconstructed = res.dialogue + res.music + res.effects
    assert np.max(np.abs(reconstructed - stereo)) < 1e-10

    # Left channel energy in dialogue stem must remain clearly stronger than right
    e_left = float(np.sum(res.dialogue[:, 0] ** 2))
    e_right = float(np.sum(res.dialogue[:, 1] ** 2))
    assert e_left > e_right * 10.0


def test_model_registry_allows_swapping_separators() -> None:
    registry = ModelTestRegistry()
    registry.register(_DummyCustomSeparator())
    assert "dummy_test" in registry.list_ids()

    sr = 48000
    buf = AudioBuffer(samples=np.ones((sr // 2, 2)) * 0.05, sample_rate=sr)
    engine = ClearVoiceEngine(separator=registry.get("dummy_test"))
    out = engine.process(buf)
    assert out.separator_id == "dummy_test"
