"""Shared 9-stage ClearVoice DSP pipeline for the Offline Audio Laboratory."""

from __future__ import annotations

import time
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, lfilter, resample_poly, sosfilt

from .metrics import analyze_metrics, apply_k_weighting, db_to_linear, linear_to_db
from .profiles import DEFAULT_MODE_ID, get_mode_profile
from .separator import DspBaselineSeparator, SourceSeparator
from .types import AudioBuffer, ModeProfile, ProcessingResult, SeparationResult


_EPS = 1e-12


def _design_high_shelf_sos(freq_hz: float, gain_db: float, q: float, sample_rate: int) -> np.ndarray:
    """Design a RBJ high-shelf biquad returned as a (1, 6) SOS array."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * min(freq_hz, 0.45 * sample_rate) / sample_rate
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    sqrt_a = np.sqrt(a_amp)

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _lr4_split(samples: np.ndarray, cutoff_hz: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal 4th-order Linkwitz-Riley (LR4) crossover split into (low, high) bands.

    Cascading two 2nd-order Butterworth filters produces -6 dB at cutoff with 0 deg
    relative phase difference, so low + high sums cleanly without comb filtering.
    """
    wn = min(cutoff_hz, 0.45 * sample_rate)
    lp_sos = butter(2, wn, btype="lowpass", fs=sample_rate, output="sos")
    hp_sos = butter(2, wn, btype="highpass", fs=sample_rate, output="sos")
    low = sosfilt(lp_sos, sosfilt(lp_sos, samples, axis=0), axis=0)
    high = sosfilt(hp_sos, sosfilt(hp_sos, samples, axis=0), axis=0)
    return low, high


def _causal_envelope(
    target: np.ndarray,
    sample_rate: int,
    attack_ms: float,
    release_ms: float,
) -> np.ndarray:
    """Strictly causal block-rate asymmetric attack/release envelope follower."""
    if target.size == 0:
        return target
    ctrl_step = max(1, int(round(0.002 * sample_rate)))
    n_orig = target.shape[0]
    n_blocks = int(np.ceil(n_orig / ctrl_step))
    padded_len = n_blocks * ctrl_step
    padded = np.pad(target, (0, padded_len - n_orig), mode="edge")
    block_vals = np.mean(padded.reshape(n_blocks, ctrl_step), axis=1)

    ctrl_sr = float(sample_rate) / float(ctrl_step)
    a_att = np.exp(-1.0 / max(1e-4, (attack_ms * 0.001) * ctrl_sr))
    a_rel = np.exp(-1.0 / max(1e-4, (release_ms * 0.001) * ctrl_sr))

    out = np.empty_like(block_vals)
    state = float(block_vals[0])
    for i in range(block_vals.size):
        x = float(block_vals[i])
        coeff = a_att if x > state else a_rel
        state = coeff * state + (1.0 - coeff) * x
        out[i] = state

    # Zero-order/causal linear interpolation using only prior block states
    prev_states = np.concatenate(([out[0]], out[:-1]))
    edges = np.arange(n_blocks, dtype=np.float64) * ctrl_step
    # Simple causal interpolation between previous block and current completed block
    sample_positions = np.arange(n_orig, dtype=np.float64)
    block_idx = np.minimum(n_blocks - 1, (sample_positions // ctrl_step).astype(int))
    frac = (sample_positions - edges[block_idx]) / float(ctrl_step)
    return prev_states[block_idx] * (1.0 - frac) + out[block_idx] * frac


def _soft_knee_gr_db(
    level_db: np.ndarray,
    thresh_db: float,
    ratio: float,
    knee_db: float,
) -> np.ndarray:
    """Compute instantaneous soft-knee gain reduction in positive dB."""
    knee = max(0.5, knee_db)
    half_knee = 0.5 * knee
    over = level_db - thresh_db
    slope = 1.0 - 1.0 / max(1.01, ratio)

    gr = np.zeros_like(level_db)
    in_knee = (over > -half_knee) & (over < half_knee)
    above_knee = over >= half_knee
    gr[in_knee] = slope * ((over[in_knee] + half_knee) ** 2) / (2.0 * knee)
    gr[above_knee] = slope * over[above_knee]
    return gr


def _causal_rms_env(samples: np.ndarray, sample_rate: int, tau_ms: float) -> np.ndarray:
    """Compute strictly causal exponential RMS envelope across stereo channels."""
    alpha = float(np.exp(-1.0 / max(1.0, tau_ms * 0.001 * sample_rate)))
    inst_pow = 0.5 * np.sum(samples**2, axis=1)
    smoothed_pow = lfilter([1.0 - alpha], [1.0, -alpha], inst_pow)
    return np.sqrt(np.maximum(smoothed_pow, _EPS))


def _design_peaking_sos(freq_hz: float, gain_db: float, q: float, sample_rate: int) -> np.ndarray:
    """Design a RBJ peaking EQ biquad returned as a (1, 6) SOS array."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * min(freq_hz, 0.45 * sample_rate) / sample_rate
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _smooth_envelope(
    target: np.ndarray,
    sample_rate: int,
    attack_ms: float,
    release_ms: float,
) -> np.ndarray:
    """Vectorized block-rate asymmetric attack/release envelope follower."""
    if target.size == 0:
        return target
    # Decimate to 2 ms control rate for fast, smooth envelope recursion
    ctrl_step = max(1, int(round(0.002 * sample_rate)))
    n_orig = target.shape[0]
    n_blocks = int(np.ceil(n_orig / ctrl_step))
    padded_len = n_blocks * ctrl_step
    padded = np.pad(target, (0, padded_len - n_orig), mode="edge")
    block_vals = np.mean(padded.reshape(n_blocks, ctrl_step), axis=1)

    ctrl_sr = float(sample_rate) / float(ctrl_step)
    a_att = np.exp(-1.0 / max(1e-4, (attack_ms * 0.001) * ctrl_sr))
    a_rel = np.exp(-1.0 / max(1e-4, (release_ms * 0.001) * ctrl_sr))

    out = np.empty_like(block_vals)
    state = float(block_vals[0])
    for i in range(block_vals.size):
        x = float(block_vals[i])
        coeff = a_att if x > state else a_rel
        state = coeff * state + (1.0 - coeff) * x
        out[i] = state

    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * ctrl_step
    return np.interp(np.arange(n_orig, dtype=np.float64), centers, out)


def _attack_hold_release_gain(
    duck_amount_01: np.ndarray,
    max_duck_db: float,
    sample_rate: int,
    attack_ms: float,
    hold_ms: float,
    release_ms: float,
) -> np.ndarray:
    """Compute linear gain <= 1.0 with hold window so background never pumps between syllables."""
    if duck_amount_01.size == 0 or max_duck_db <= 0.0:
        return np.ones_like(duck_amount_01)

    hold_samples = max(1, int(round(hold_ms * 0.001 * sample_rate)))
    held = maximum_filter1d(np.clip(duck_amount_01, 0.0, 1.0), size=hold_samples, mode="nearest")
    smoothed = _smooth_envelope(held, sample_rate, attack_ms=attack_ms, release_ms=release_ms)
    gain_db = -max_duck_db * np.clip(smoothed, 0.0, 1.0)
    return np.asarray(db_to_linear(gain_db), dtype=np.float64)


class ClearVoiceEngine:
    """Shared 9-stage DSP engine parameterized by ModeProfile and SourceSeparator."""

    def __init__(self, separator: SourceSeparator | None = None) -> None:
        self.separator: SourceSeparator = separator or DspBaselineSeparator()

    def process(
        self,
        audio: AudioBuffer,
        mode_id: str = DEFAULT_MODE_ID,
        strength: float = 1.0,
        bypass: bool = False,
    ) -> ProcessingResult:
        """Run the full 9-stage pipeline on a stereo AudioBuffer."""
        t_start = time.perf_counter()
        profile = get_mode_profile(mode_id)
        clamped_strength = float(np.clip(strength, 0.0, 1.5))
        stage_timings: dict[str, float] = {}

        # Stage 1: Input format conversion (already stereo float64 AudioBuffer, make defensive copy)
        t0 = time.perf_counter()
        dry = np.nan_to_num(audio.samples.astype(np.float64, copy=True), nan=0.0, posinf=1.0, neginf=-1.0)
        sr = audio.sample_rate
        stage_timings["1_input_convert"] = (time.perf_counter() - t0) * 1000.0

        # Stage 2 & 3: Audio analysis & interchangeable 3-stem separation
        t0 = time.perf_counter()
        separation = self.separator.separate(audio)
        stage_timings["2_3_analyze_and_separate"] = (time.perf_counter() - t0) * 1000.0

        input_metrics = analyze_metrics(audio, separation)

        if bypass or clamped_strength == 0.0 or dry.shape[0] == 0:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            out_buf = AudioBuffer(
                samples=dry.copy(),
                sample_rate=sr,
                source_channels=audio.source_channels,
                source_sample_width=audio.source_sample_width,
            )
            return ProcessingResult(
                input_audio=audio,
                output_audio=out_buf,
                input_metrics=input_metrics,
                output_metrics=input_metrics,
                separation=separation,
                processing_time_sec=elapsed,
                realtime_factor=elapsed / max(1e-6, audio.duration_sec),
                mode_id=mode_id,
                strength=clamped_strength,
                separator_id=self.separator.separator_id,
                stage_timings_ms=stage_timings,
            )

        # Stage 4: Dialogue intelligibility enhancement
        t0 = time.perf_counter()
        enhanced_dialogue = self._enhance_dialogue(
            separation.dialogue,
            separation.dialogue_confidence,
            sr,
            profile,
            clamped_strength,
        )
        stage_timings["4_dialogue_enhance"] = (time.perf_counter() - t0) * 1000.0

        # Stage 5: Adaptive music & effects management (safe residual blend, never mutes)
        t0 = time.perf_counter()
        mixed = self._adaptive_mix(
            dry=dry,
            enhanced_dialogue=enhanced_dialogue,
            separation=separation,
            sample_rate=sr,
            profile=profile,
            strength=clamped_strength,
        )
        stage_timings["5_adaptive_mix"] = (time.perf_counter() - t0) * 1000.0

        # Stage 6: Program-dependent dynamic-range compression
        t0 = time.perf_counter()
        compressed = self._dynamic_range_compress(mixed, sr, profile, clamped_strength)
        stage_timings["6_dynamic_range"] = (time.perf_counter() - t0) * 1000.0

        # Stage 7: Final loudness control (gated LUFS target + bounded makeup)
        t0 = time.perf_counter()
        leveled = self._loudness_control(compressed, sr, profile, clamped_strength)
        stage_timings["7_loudness_control"] = (time.perf_counter() - t0) * 1000.0

        # Stage 8: 4x oversampled lookahead true-peak limiter
        t0 = time.perf_counter()
        limited = self._true_peak_limit(leveled, sr, profile)
        stage_timings["8_true_peak_limiter"] = (time.perf_counter() - t0) * 1000.0

        # Stage 9: Output format conversion (safe float64 stereo range)
        t0 = time.perf_counter()
        final_samples = np.clip(np.nan_to_num(limited, nan=0.0), -0.9999, 0.9999)
        output_audio = AudioBuffer(
            samples=final_samples,
            sample_rate=sr,
            source_channels=audio.source_channels,
            source_sample_width=audio.source_sample_width,
        )
        stage_timings["9_output_convert"] = (time.perf_counter() - t0) * 1000.0

        output_metrics = analyze_metrics(output_audio, separation)
        elapsed = max(1e-6, time.perf_counter() - t_start)

        return ProcessingResult(
            input_audio=audio,
            output_audio=output_audio,
            input_metrics=input_metrics,
            output_metrics=output_metrics,
            separation=separation,
            processing_time_sec=elapsed,
            realtime_factor=elapsed / max(1e-6, audio.duration_sec),
            mode_id=mode_id,
            strength=clamped_strength,
            separator_id=self.separator.separator_id,
            stage_timings_ms=stage_timings,
        )

    def _enhance_dialogue(
        self,
        dialogue: np.ndarray,
        dialogue_conf: np.ndarray,
        sample_rate: int,
        profile: ModeProfile,
        strength: float,
    ) -> np.ndarray:
        """Clean low rumble, add gentle presence EQ, and apply soft upward speech compression."""
        # Gentle 2nd-order high-pass to keep explosion sub-bass out of boosted speech
        hp_sos = butter(2, min(profile.dialogue_highpass_hz, 0.4 * sample_rate), btype="highpass", fs=sample_rate, output="sos")
        cleaned = sosfilt(hp_sos, dialogue, axis=0)

        # Gentle presence shelf / bell for consonant clarity (scaled by strength)
        presence_db = profile.dialogue_presence_db * min(1.25, strength)
        eq_sos = _design_peaking_sos(profile.dialogue_presence_hz, presence_db, q=0.9, sample_rate=sample_rate)
        # Mild upper-clarity air shelf (+1.2 dB max) so voices remain natural
        air_sos = _design_high_shelf_sos(5500.0, 0.35 * presence_db, q=0.707, sample_rate=sample_rate)
        eq_dlg = sosfilt(air_sos, sosfilt(eq_sos, cleaned, axis=0), axis=0)

        # Blend EQ only where dialogue confidence is meaningful so residual background isn't brightened
        eq_mix = (0.35 + 0.65 * dialogue_conf)[:, None]
        toned = cleaned * (1.0 - eq_mix) + eq_dlg * eq_mix

        # Upward compression for quiet speech (never boosts background noise floor below -52 dBFS)
        rms_win = max(1, int(0.030 * sample_rate))
        mono_sq = np.mean(toned**2, axis=1)
        local_rms = np.sqrt(uniform_filter1d(mono_sq, size=rms_win, mode="nearest") + _EPS)
        local_db = linear_to_db(local_rms, floor_db=-90.0)

        thresh = profile.dialogue_upward_threshold_db
        noise_floor_db = -54.0
        # Active upward region between noise_floor and threshold
        below_thresh = np.maximum(0.0, thresh - local_db)
        floor_taper = np.clip((local_db - noise_floor_db) / 10.0, 0.0, 1.0)
        upward_gain_db = below_thresh * (1.0 - 1.0 / max(1.01, profile.dialogue_upward_ratio))
        upward_gain_db = np.minimum(upward_gain_db, profile.dialogue_upward_max_boost_db * strength)
        upward_gain_db *= floor_taper * dialogue_conf

        total_dlg_gain_db = upward_gain_db + profile.dialogue_makeup_db * strength * dialogue_conf
        smooth_gain_db = _smooth_envelope(total_dlg_gain_db, sample_rate, attack_ms=15.0, release_ms=140.0)
        gain_lin = np.asarray(db_to_linear(smooth_gain_db), dtype=np.float64)[:, None]

        return toned * gain_lin

    def _adaptive_mix(
        self,
        dry: np.ndarray,
        enhanced_dialogue: np.ndarray,
        separation: SeparationResult,
        sample_rate: int,
        profile: ModeProfile,
        strength: float,
    ) -> np.ndarray:
        """Duck music and effects smoothly during speech while safeguarding overlap quality."""
        dlg_conf = separation.dialogue_confidence
        trans_risk = separation.transient_risk

        # Only duck non-dialogue proportionally to sensitivity & speech presence
        duck_driver = np.clip(dlg_conf * profile.dialogue_duck_sensitivity * strength, 0.0, 1.0)

        music_gain = _attack_hold_release_gain(
            duck_driver,
            max_duck_db=profile.music_duck_max_db * min(1.2, strength),
            sample_rate=sample_rate,
            attack_ms=profile.duck_attack_ms,
            hold_ms=profile.duck_hold_ms,
            release_ms=profile.duck_release_ms,
        )[:, None]

        sfx_gain = _attack_hold_release_gain(
            duck_driver,
            max_duck_db=profile.effects_duck_max_db * min(1.2, strength),
            sample_rate=sample_rate,
            attack_ms=profile.duck_attack_ms,
            hold_ms=profile.duck_hold_ms,
            release_ms=profile.duck_release_ms,
        )[:, None]

        stem_mix = (
            enhanced_dialogue
            + separation.music * music_gain
            + separation.effects * sfx_gain
        )

        # Sound-quality safety guard: when transients (explosions) overlap speech,
        # keep a controlled minimum dry blend so separation errors never chop voices.
        overlap = dlg_conf * trans_risk
        safety_blend = np.clip(profile.dry_safety_blend + 0.18 * overlap, 0.0, 0.65)[:, None]
        return stem_mix * (1.0 - safety_blend) + dry * safety_blend

    def _compress_band(
        self,
        band: np.ndarray,
        sample_rate: int,
        thresh_db: float,
        ratio: float,
        knee_db: float,
        attack_ms: float,
        release_ms: float,
    ) -> np.ndarray:
        """Apply causal soft-knee RMS compression to a single frequency band."""
        rms_env = _causal_rms_env(band, sample_rate, tau_ms=25.0)
        level_db = linear_to_db(rms_env, floor_db=-90.0)
        gr_db = _soft_knee_gr_db(level_db, thresh_db=thresh_db, ratio=ratio, knee_db=knee_db)
        smooth_gr = _causal_envelope(gr_db, sample_rate, attack_ms=attack_ms, release_ms=release_ms)
        gain = np.asarray(db_to_linear(-smooth_gr), dtype=np.float64)[:, None]
        return band * gain

    def _dynamic_range_compress(
        self,
        samples: np.ndarray,
        sample_rate: int,
        profile: ModeProfile,
        strength: float,
    ) -> np.ndarray:
        """3-band LR4 multiband DRC (Low <180 Hz, Mid 180-4200 Hz, High >4200 Hz).

        Compressing sub-bass explosions independently prevents broadband pumping of
        concurrent dialogue in the mid band.
        """
        low, mid_high = _lr4_split(samples, 180.0, sample_rate)
        mid, high = _lr4_split(mid_high, 4200.0, sample_rate)

        s_scale = min(1.25, strength)
        base_ratio = 1.0 + (profile.comp_ratio - 1.0) * s_scale

        # Low band (<180 Hz): firmer threshold & faster attack to catch sub-bass explosions
        low_out = self._compress_band(
            low,
            sample_rate,
            thresh_db=profile.comp_threshold_db - 2.0,
            ratio=1.0 + (base_ratio - 1.0) * 1.25,
            knee_db=profile.comp_knee_db,
            attack_ms=max(4.0, profile.comp_attack_ms * 0.7),
            release_ms=profile.comp_release_ms,
        )
        # Mid band (180-4200 Hz): gentler ratio & higher threshold to protect dialogue expressiveness
        mid_out = self._compress_band(
            mid,
            sample_rate,
            thresh_db=profile.comp_threshold_db + 3.0,
            ratio=1.0 + (base_ratio - 1.0) * 0.70,
            knee_db=profile.comp_knee_db + 2.0,
            attack_ms=profile.comp_attack_ms * 1.2,
            release_ms=profile.comp_release_ms * 1.15,
        )
        # High band (>4200 Hz): tame sharp gunfire cracks and harsh transients
        high_out = self._compress_band(
            high,
            sample_rate,
            thresh_db=profile.comp_threshold_db,
            ratio=base_ratio,
            knee_db=profile.comp_knee_db,
            attack_ms=max(3.0, profile.comp_attack_ms * 0.65),
            release_ms=profile.comp_release_ms * 0.85,
        )
        return low_out + mid_out + high_out

    def _loudness_control(
        self,
        samples: np.ndarray,
        sample_rate: int,
        profile: ModeProfile,
        strength: float,
    ) -> np.ndarray:
        """Causal sliding-window gated K-weighted loudness AGC (no future peeking).

        Uses a 1.8 s causal K-weighted leaky integrator at 10 ms block steps and holds
        the learned gain across silence/pauses (< -54 LUFS) so noise floors are not boosted.
        """
        if samples.shape[0] == 0:
            return samples

        kw = apply_k_weighting(samples, sample_rate)
        block_step = max(1, int(round(0.010 * sample_rate)))
        n_orig = samples.shape[0]
        n_blocks = int(np.ceil(n_orig / block_step))
        padded_len = n_blocks * block_step

        inst_pow = np.sum(kw**2, axis=1)
        padded_pow = np.pad(inst_pow, (0, padded_len - n_orig), mode="constant")
        block_pow = np.mean(padded_pow.reshape(n_blocks, block_step), axis=1)

        # Causal 1.8 s leaky loudness integrator + initial 200 ms fast settle
        alpha_lufs = float(np.exp(-0.010 / 1.8))
        alpha_gain_att = float(np.exp(-0.010 / 0.25))
        alpha_gain_rel = float(np.exp(-0.010 / 1.40))

        max_boost = profile.max_makeup_gain_db * min(1.2, strength)
        s_scale = min(1.0, strength)

        lufs_pow_state = float(block_pow[0])
        gain_db_state = 0.0
        block_gains_db = np.empty(n_blocks, dtype=np.float64)

        for i in range(n_blocks):
            bp = float(block_pow[i])
            inst_lufs = -0.691 + 10.0 * np.log10(max(bp, _EPS))

            if inst_lufs > -54.0:
                # Active audio: update causal sliding loudness estimate & target gain
                lufs_pow_state = alpha_lufs * lufs_pow_state + (1.0 - alpha_lufs) * bp
                est_lufs = -0.691 + 10.0 * np.log10(max(lufs_pow_state, _EPS))
                target_gain = float(np.clip((profile.target_lufs - est_lufs) * s_scale, -12.0, max_boost))
            else:
                # Silence / quiet pause: hold previous target without boosting noise floor
                target_gain = min(gain_db_state, 0.0) if i == 0 else gain_db_state

            coeff = alpha_gain_att if target_gain < gain_db_state else alpha_gain_rel
            gain_db_state = coeff * gain_db_state + (1.0 - coeff) * target_gain
            block_gains_db[i] = gain_db_state

        prev_gains = np.concatenate(([block_gains_db[0]], block_gains_db[:-1]))
        edges = np.arange(n_blocks, dtype=np.float64) * block_step
        sample_positions = np.arange(n_orig, dtype=np.float64)
        block_idx = np.minimum(n_blocks - 1, (sample_positions // block_step).astype(int))
        frac = (sample_positions - edges[block_idx]) / float(block_step)
        gain_db_samples = prev_gains[block_idx] * (1.0 - frac) + block_gains_db[block_idx] * frac

        gain = np.asarray(db_to_linear(gain_db_samples), dtype=np.float64)[:, None]
        return samples * gain

    def _true_peak_limit(
        self,
        samples: np.ndarray,
        sample_rate: int,
        profile: ModeProfile,
    ) -> np.ndarray:
        """4x oversampled lookahead true-peak limiter guaranteeing ceiling <= limiter_ceiling_dbtp."""
        if samples.shape[0] == 0:
            return samples

        ceiling_lin = float(db_to_linear(profile.limiter_ceiling_dbtp))
        lookahead_samples = max(1, int(round(profile.limiter_lookahead_ms * 0.001 * sample_rate)))

        # 4x oversample to detect inter-sample peaks accurately
        upsampled = resample_poly(samples, 4, 1, axis=0)
        up_abs = np.max(np.abs(upsampled), axis=1)
        # Pool every 4 oversampled points back to base-rate peak per sample
        usable = (up_abs.shape[0] // 4) * 4
        base_tp = np.max(up_abs[:usable].reshape(-1, 4), axis=1)
        if base_tp.shape[0] < samples.shape[0]:
            base_tp = np.pad(base_tp, (0, samples.shape[0] - base_tp.shape[0]), mode="edge")
        base_tp = np.maximum(base_tp[: samples.shape[0]], np.max(np.abs(samples), axis=1))

        # Lookahead peak window so gain reduces smoothly BEFORE transient arrives
        pad_right = np.pad(base_tp, (0, lookahead_samples), mode="edge")
        lookahead_peak = maximum_filter1d(pad_right, size=lookahead_samples + 1, origin=-(lookahead_samples // 2))[: samples.shape[0]]

        required_gain = np.minimum(1.0, ceiling_lin / np.maximum(lookahead_peak, _EPS))

        # Smooth release on gain recovery at 0.33 ms block rate (fast + strict ceiling)
        block_step = max(1, int(round(0.00033 * sample_rate)))
        n_orig = required_gain.size
        n_blocks = int(np.ceil(n_orig / block_step))
        padded_req = np.pad(required_gain, (0, n_blocks * block_step - n_orig), mode="edge")
        block_min = np.min(padded_req.reshape(n_blocks, block_step), axis=1)

        ctrl_sr = float(sample_rate) / float(block_step)
        rel_coeff = np.exp(-1.0 / max(1.0, profile.limiter_release_ms * 0.001 * ctrl_sr))
        block_gain = np.empty_like(block_min)
        g = 1.0
        for i in range(block_min.size):
            req = float(block_min[i])
            if req < g:
                g = min(req, 0.25 * g + 0.75 * req)
            else:
                g = min(req, rel_coeff * g + (1.0 - rel_coeff) * req)
            block_gain[i] = g

        centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * block_step
        interp_gain = np.interp(np.arange(n_orig, dtype=np.float64), centers, block_gain)
        smoothed_gain = np.minimum(interp_gain, required_gain)

        limited = samples * smoothed_gain[:, None]

        # Final safety clamp in case of ultra-steep inter-sample residual
        post_up = resample_poly(limited, 4, 1, axis=0)
        post_tp = float(max(np.max(np.abs(limited)), np.max(np.abs(post_up))))
        if post_tp > ceiling_lin:
            limited = limited * (ceiling_lin / (post_tp + _EPS))
        return limited
