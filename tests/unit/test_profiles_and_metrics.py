"""Unit tests for mode profiles, BS.1770-4 loudness metrics, and true-peak limiting."""

import numpy as np
import pytest

from laboratory.audio_lab.metrics import analyze_metrics, compute_true_peak_dbtp
from laboratory.audio_lab.pipeline import ClearVoiceEngine
from laboratory.audio_lab.profiles import DEFAULT_MODE_ID, MODE_PROFILES, get_mode_profile, list_mode_profiles
from laboratory.audio_lab.types import AudioBuffer


def test_five_canonical_modes_exist() -> None:
    expected = {"smart_balance", "dialogue_boost", "cinema", "night", "volume_leveler"}
    assert set(MODE_PROFILES.keys()) == expected
    assert DEFAULT_MODE_ID == "smart_balance"
    assert len(list_mode_profiles()) == 5
    with pytest.raises(ValueError):
        get_mode_profile("nonexistent_mode")


def test_lufs_and_true_peak_calibration() -> None:
    sr = 48000
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False)
    # 1 kHz stereo sine at 0.1 amplitude (-20 dBFS peak)
    sine = 0.1 * np.sin(2.0 * np.pi * 1000.0 * t)
    buf = AudioBuffer(samples=np.column_stack((sine, sine)), sample_rate=sr)
    metrics = analyze_metrics(buf)
    assert -20.5 < metrics.sample_peak_dbfs < -19.5
    assert -20.5 < metrics.true_peak_dbtp < -19.5
    # 1 kHz stereo sine at 0.1 peak has RMS ~ -23 dBFS per ch, summed K-weighted ~ -20.5 LUFS
    assert -21.5 < metrics.integrated_lufs < -19.0


def test_true_peak_limiter_caps_extreme_impulses() -> None:
    sr = 48000
    n = sr
    sig = np.zeros((n, 2), dtype=np.float64)
    # Extreme overshoots (clipped/hot internal samples)
    sig[10000:10200, :] = 0.99
    sig[24000, :] = 0.99
    buf = AudioBuffer(samples=sig, sample_rate=sr)
    engine = ClearVoiceEngine()
    res = engine.process(buf, mode_id="night", strength=1.2)
    tp = compute_true_peak_dbtp(res.output_audio.samples)
    assert tp <= -1.4
    assert res.output_metrics.clipped_samples == 0
