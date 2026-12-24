"""Audio quality, loudness (ITU-R BS.1770-4 K-weighted), true-peak, and stem metrics."""

from __future__ import annotations

import numpy as np
from scipy.signal import bilinear, lfilter, resample_poly

from .types import AudioBuffer, AudioMetrics, SeparationResult


_EPS = 1e-12


def db_to_linear(db: float | np.ndarray) -> float | np.ndarray:
    """Convert decibels to linear amplitude."""
    return np.power(10.0, np.asarray(db, dtype=np.float64) / 20.0)


def linear_to_db(lin: float | np.ndarray, floor_db: float = -120.0) -> float | np.ndarray:
    """Convert linear amplitude to decibels with a safe noise floor."""
    arr = np.maximum(np.abs(lin), 10.0 ** (floor_db / 20.0))
    return 20.0 * np.log10(arr)


def compute_k_weighting_filters(sample_rate: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Design ITU-R BS.1770-4 K-weighting stage 1 (high-shelf) and stage 2 (RLB high-pass)."""
    # Stage 1: acoustic head-effect high shelf (+4 dB above ~1681 Hz)
    f0 = 1681.974450955533
    gain_db = 3.999843853973347
    q = 0.7071752369554196
    k = np.tan(np.pi * f0 / sample_rate)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    # Stage 2: RLB high-pass (~38 Hz) via bilinear transform
    f_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    w0 = 2.0 * np.pi * f_hp
    b_s = np.array([1.0, 0.0, 0.0])
    a_s = np.array([1.0, w0 / q_hp, w0 * w0])
    b2, a2 = bilinear(b_s, a_s, fs=sample_rate)
    return (b1, a1), (b2, a2)


def apply_k_weighting(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply BS.1770-4 K-weighting to stereo audio."""
    (b1, a1), (b2, a2) = compute_k_weighting_filters(sample_rate)
    y = lfilter(b1, a1, samples, axis=0)
    return lfilter(b2, a2, y, axis=0)


def compute_true_peak_dbtp(samples: np.ndarray, oversample: int = 4) -> float:
    """Estimate inter-sample true peak in dBTP using 4x polyphase oversampling."""
    if samples.size == 0:
        return -120.0
    if oversample <= 1:
        peak = float(np.max(np.abs(samples)))
        return float(linear_to_db(peak))
    upsampled = resample_poly(samples, oversample, 1, axis=0)
    peak = float(max(np.max(np.abs(samples)), np.max(np.abs(upsampled))))
    return float(linear_to_db(peak))


def compute_gated_lufs(
    samples: np.ndarray,
    sample_rate: int,
) -> tuple[float, float, float, float]:
    """Compute (integrated_lufs, short_term_max, short_term_min, lra_lu) per BS.1770-4."""
    if samples.shape[0] < max(1, int(0.1 * sample_rate)):
        mean_sq = float(np.mean(samples**2)) + _EPS
        lufs = -0.691 + 10.0 * np.log10(mean_sq)
        return lufs, lufs, lufs, 0.0

    kw = apply_k_weighting(samples, sample_rate)
    power = np.sum(kw**2, axis=1)  # stereo channel weights G=1.0 each

    # 400 ms gating blocks with 100 ms hop
    block_len = max(1, int(0.4 * sample_rate))
    hop_len = max(1, int(0.1 * sample_rate))

    if samples.shape[0] < block_len:
        mean_pow = float(np.mean(power)) + _EPS
        lufs = -0.691 + 10.0 * np.log10(mean_pow)
        return lufs, lufs, lufs, 0.0

    csum = np.concatenate(([0.0], np.cumsum(power)))
    starts = np.arange(0, samples.shape[0] - block_len + 1, hop_len)
    block_powers = (csum[starts + block_len] - csum[starts]) / float(block_len)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_powers, _EPS))

    # Absolute gate (-70 LUFS) then relative gate (-10 LU)
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        integrated = -70.0
    else:
        ungated_pow = float(np.mean(block_powers[abs_mask]))
        rel_thresh = -0.691 + 10.0 * np.log10(max(ungated_pow, _EPS)) - 10.0
        rel_mask = block_powers > (10.0 ** ((rel_thresh + 0.691) / 10.0))
        gated_pow = float(np.mean(block_powers[rel_mask])) if np.any(rel_mask) else ungated_pow
        integrated = -0.691 + 10.0 * np.log10(max(gated_pow, _EPS))

    # 3-second short-term windows for LRA & dynamic swings (fallback to <=1s for short clips)
    st_sec = 3.0 if samples.shape[0] >= int(3.2 * sample_rate) else 1.0
    st_len = min(samples.shape[0], max(1, int(st_sec * sample_rate)))
    st_starts = np.arange(0, max(1, samples.shape[0] - st_len + 1), hop_len)
    st_powers = (csum[st_starts + st_len] - csum[st_starts]) / float(st_len)
    st_lufs = -0.691 + 10.0 * np.log10(np.maximum(st_powers, _EPS))

    st_active = st_lufs[st_lufs > -70.0]
    if st_active.size >= 2:
        rel_lra_thresh = integrated - 20.0
        st_lra = st_active[st_active >= rel_lra_thresh]
        if st_lra.size >= 2:
            lra = float(np.percentile(st_lra, 95.0) - np.percentile(st_lra, 10.0))
        else:
            lra = float(np.max(st_active) - np.min(st_active))
        st_max = float(np.max(st_active))
        st_min = float(np.min(st_active))
    else:
        lra = 0.0
        st_max = integrated
        st_min = integrated

    return float(integrated), st_max, st_min, max(0.0, lra)


def analyze_metrics(
    audio: AudioBuffer,
    separation: SeparationResult | None = None,
) -> AudioMetrics:
    """Compute comprehensive objective metrics for an AudioBuffer."""
    samples = audio.samples
    sr = audio.sample_rate
    sample_peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    sample_peak_dbfs = float(linear_to_db(sample_peak))
    true_peak_dbtp = compute_true_peak_dbtp(samples)

    rms = float(np.sqrt(np.mean(samples**2) + _EPS))
    rms_dbfs = float(linear_to_db(rms))
    crest_factor_db = max(0.0, sample_peak_dbfs - rms_dbfs)
    clipped_samples = int(np.sum(np.abs(samples) >= 0.9999))

    integrated_lufs, st_max, st_min, lra = compute_gated_lufs(samples, sr)

    # Stereo correlation between L and R
    left = samples[:, 0]
    right = samples[:, 1]
    denom = float(np.sqrt(np.sum(left**2) * np.sum(right**2))) + _EPS
    stereo_corr = float(np.clip(np.sum(left * right) / denom, -1.0, 1.0))

    if separation is not None and separation.dialogue_confidence.size > 0:
        active = separation.dialogue_confidence > 0.35
        dialogue_activity_pct = float(100.0 * np.mean(active))
        if np.any(active):
            dlg_rms = float(np.sqrt(np.mean(separation.dialogue[active] ** 2) + _EPS))
            bg = separation.music[active] + separation.effects[active]
            bg_rms = float(np.sqrt(np.mean(bg**2) + _EPS))
            dlg_to_bg = float(linear_to_db(dlg_rms / bg_rms))
        else:
            dlg_to_bg = 0.0
    else:
        dialogue_activity_pct = 0.0
        dlg_to_bg = 0.0

    return AudioMetrics(
        duration_sec=audio.duration_sec,
        sample_rate=sr,
        channels=audio.source_channels,
        sample_peak_dbfs=sample_peak_dbfs,
        true_peak_dbtp=true_peak_dbtp,
        rms_dbfs=rms_dbfs,
        integrated_lufs=integrated_lufs,
        short_term_lufs_max=st_max,
        short_term_lufs_min=st_min,
        loudness_range_lu=lra,
        crest_factor_db=crest_factor_db,
        clipped_samples=clipped_samples,
        dialogue_activity_pct=dialogue_activity_pct,
        dialogue_to_background_db=dlg_to_bg,
        stereo_correlation=stereo_corr,
    )
