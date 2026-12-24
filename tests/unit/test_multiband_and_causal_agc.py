"""Tests for 3-band LR4 multiband DRC isolation and causal sliding-window loudness AGC."""

import numpy as np

from laboratory.audio_lab.pipeline import ClearVoiceEngine, _lr4_split
from laboratory.audio_lab.profiles import get_mode_profile


def test_lr4_three_band_crossover_sums_cleanly() -> None:
    sr = 48000
    rng = np.random.default_rng(7)
    noise = rng.standard_normal((sr, 2)) * 0.2
    low, mid_high = _lr4_split(noise, 180.0, sr)
    mid, high = _lr4_split(mid_high, 4200.0, sr)
    reconstructed = low + mid + high

    in_rms = float(np.sqrt(np.mean(noise**2)))
    out_rms = float(np.sqrt(np.mean(reconstructed**2)))
    # LR4 cascade across two distant crossovers preserves broadband energy within <0.25 dB
    diff_db = abs(20.0 * np.log10(out_rms / in_rms))
    assert diff_db < 0.25


def test_sub_bass_explosion_does_not_crush_midband_dialogue() -> None:
    sr = 48000
    n = 2 * sr
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Steady 1 kHz dialogue-band tone across whole clip
    mid_tone = 0.08 * np.sin(2.0 * np.pi * 1000.0 * t)
    # Massive 55 Hz sub-bass explosion only during second half (1.0s - 2.0s)
    sub_boom = np.where(t >= 1.0, 0.75 * np.sin(2.0 * np.pi * 55.0 * t), 0.0)

    sig = np.column_stack((mid_tone + sub_boom, mid_tone + sub_boom))
    engine = ClearVoiceEngine()
    profile = get_mode_profile("smart_balance")
    compressed = engine._dynamic_range_compress(sig, sr, profile, strength=1.0)

    # Measure 1 kHz tone amplitude via narrow bandpass before vs during the 55 Hz boom
    from scipy.signal import butter, sosfilt

    bp_1k = butter(2, [800.0, 1250.0], btype="bandpass", fs=sr, output="sos")
    mid_comp = sosfilt(bp_1k, compressed, axis=0)
    rms_before = float(np.sqrt(np.mean(mid_comp[int(0.3 * sr) : int(0.9 * sr)] ** 2)))
    rms_during = float(np.sqrt(np.mean(mid_comp[int(1.3 * sr) : int(1.9 * sr)] ** 2)))

    # With 3-band DRC, 55 Hz boom must not pump down 1 kHz speech-band energy (> -1.0 dB change)
    drop_db = 20.0 * np.log10(rms_during / max(rms_before, 1e-12))
    assert drop_db > -1.0


def test_loudness_control_is_strictly_causal() -> None:
    sr = 48000
    n = 4 * sr
    t = np.arange(n, dtype=np.float64) / float(sr)

    base = 0.08 * np.sin(2.0 * np.pi * 500.0 * t)
    sig_a = np.column_stack((base, base))
    sig_b = sig_a.copy()
    # Huge loud burst only after t = 2.5s in sig_b
    sig_b[int(2.5 * sr) :] += 0.7 * np.sin(2.0 * np.pi * 200.0 * t[int(2.5 * sr) :])[:, None]

    engine = ClearVoiceEngine()
    profile = get_mode_profile("smart_balance")

    out_a = engine._loudness_control(sig_a, sr, profile, strength=1.0)
    out_b = engine._loudness_control(sig_b, sr, profile, strength=1.0)

    # First 2.0 seconds must be bit-for-bit identical (zero future peeking)
    assert np.allclose(out_a[: int(2.0 * sr)], out_b[: int(2.0 * sr)], atol=1e-12)
