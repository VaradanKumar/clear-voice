"""Interchangeable audio source separation interface and DSP baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from .types import AudioBuffer, SeparationResult


_EPS = 1e-12


class SourceSeparator(ABC):
    """Abstract base class for 3-stem (dialogue, music, effects) separators."""

    separator_id: str = "base"
    display_name: str = "Base Separator"

    @abstractmethod
    def separate(self, audio: AudioBuffer) -> SeparationResult:
        """Estimate dialogue, music, and effects stems plus control envelopes."""


class DspBaselineSeparator(SourceSeparator):
    """Artifact-safe DSP baseline estimator with exact stem energy conservation.

    Uses STFT soft ratio masks derived from speech-formant dominance, inter-channel
    coherence (preserving stereo panning), harmonic/percussive continuity, and
    transient/spectral-flatness cues. Applying identical smoothed real masks to L and R
    preserves stereo imaging and satisfies dialogue + music + effects == input.
    """

    separator_id = "dsp_baseline"
    display_name = "DSP Baseline (Phase-Intact Soft Mask)"

    def __init__(self, n_fft: int = 2048, hop_length: int = 512) -> None:
        self.n_fft = n_fft
        self.hop_length = hop_length

    def separate(self, audio: AudioBuffer) -> SeparationResult:
        samples = audio.samples
        sr = audio.sample_rate
        n_samples = samples.shape[0]

        if n_samples == 0:
            empty = np.zeros_like(samples)
            env = np.zeros((0,), dtype=np.float64)
            return SeparationResult(
                dialogue=empty,
                music=empty,
                effects=empty,
                dialogue_confidence=env,
                transient_risk=env,
                separator_id=self.separator_id,
            )

        n_fft = min(self.n_fft, max(256, 2 ** int(np.floor(np.log2(max(256, n_samples))))))
        hop = min(self.hop_length, n_fft // 4)
        noverlap = n_fft - hop

        freqs, times, z_l = stft(
            samples[:, 0],
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=noverlap,
            boundary="zeros",
            padded=True,
        )
        _, _, z_r = stft(
            samples[:, 1],
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=noverlap,
            boundary="zeros",
            padded=True,
        )

        mag_l = np.abs(z_l)
        mag_r = np.abs(z_r)
        power_l = mag_l**2
        power_r = mag_r**2
        power_tot = power_l + power_r + _EPS

        # Pan-invariant inter-channel coherence in [0, 1]
        cross = np.abs(z_l * np.conj(z_r))
        coherence = np.clip(cross / (np.sqrt(power_l * power_r) + _EPS), 0.0, 1.0)

        # Mid vs side ratio (useful as a gentle prior, never forcing mono)
        mid_power = 0.5 * np.abs(z_l + z_r) ** 2
        side_power = 0.5 * np.abs(z_l - z_r) ** 2
        center_ratio = mid_power / (mid_power + side_power + _EPS)

        # Smooth magnitude spectrogram for HPSS-like tonal vs transient separation
        mag_avg = np.sqrt(0.5 * power_tot)
        tonal_mag = uniform_filter(mag_avg, size=(1, 9), mode="nearest")
        percussive_mag = uniform_filter(mag_avg, size=(9, 1), mode="nearest")
        tonal_ratio = (tonal_mag**2) / (tonal_mag**2 + percussive_mag**2 + _EPS)

        # Spectral flux (positive frame-to-frame magnitude increase) -> transient / explosion cue
        mag_diff = np.maximum(0.0, np.diff(mag_avg, axis=1, prepend=mag_avg[:, :1]))
        frame_flux = np.sum(mag_diff, axis=0) / (np.sum(mag_avg, axis=0) + _EPS)
        transient_frame = np.clip((frame_flux - 0.14) / 0.35, 0.0, 1.0)

        # Frequency band weights
        speech_band = self._speech_band_weight(freqs)[:, None]
        low_rumble = np.exp(-0.5 * (freqs / 110.0) ** 2)[:, None]

        # Frame-level speech cues in 220 Hz - 3800 Hz
        speech_bins = (freqs >= 220.0) & (freqs <= 3800.0)
        low_bins = freqs < 150.0
        high_bins = freqs > 5000.0

        p_speech = np.sum(power_tot[speech_bins, :], axis=0) + _EPS
        p_low = np.sum(power_tot[low_bins, :], axis=0) + _EPS
        p_high = np.sum(power_tot[high_bins, :], axis=0) + _EPS
        p_frame = np.sum(power_tot, axis=0) + _EPS

        # Spectral flatness in speech band: speech formants are peaky (low flatness),
        # while explosions / gunfire / noise are flat (near 1.0).
        sb_power = np.maximum(power_tot[speech_bins, :], _EPS)
        geom_mean = np.exp(np.mean(np.log(sb_power), axis=0))
        arith_mean = np.mean(sb_power, axis=0)
        speech_flatness = np.clip(geom_mean / (arith_mean + _EPS), 0.0, 1.0)
        formant_score = np.clip((0.55 - speech_flatness) / 0.40, 0.0, 1.0)

        # Speech energy vs low-end rumble and broadband hiss
        speech_dom = np.clip((p_speech / (p_speech + 1.3 * p_low + 0.9 * p_high + _EPS) - 0.25) / 0.50, 0.0, 1.0)

        # Syllabic modulation (temporal contrast in speech-band envelope across ~60-350 ms)
        sb_rms_frame = np.sqrt(p_speech / max(1, int(np.sum(speech_bins))))
        fast_env = uniform_filter(sb_rms_frame, size=3, mode="nearest")
        slow_env = uniform_filter(sb_rms_frame, size=25, mode="nearest")
        mod_ratio = np.abs(fast_env - slow_env) / (slow_env + _EPS)
        syllabic_score = np.clip((mod_ratio - 0.08) / 0.35, 0.0, 1.0)

        # Frame energy gate so near-silence doesn't falsely trigger dialogue ducking
        frame_db = 10.0 * np.log10(p_frame / max(1, freqs.size) + _EPS)
        active_gate = np.clip((frame_db - (-56.0)) / 14.0, 0.0, 1.0)

        # Speech-band coherence favors coherent localized voices over diffuse reverb/stereo music
        sb_coh = np.sum(coherence[speech_bins, :] * power_tot[speech_bins, :], axis=0) / p_speech
        coh_score = np.clip((sb_coh - 0.40) / 0.45, 0.0, 1.0)

        # Require both syllabic cadence and localized coherence so sustained wide-stereo music
        # pads do not trigger false dialogue ducking.
        syllabic_gate = 0.15 + 0.85 * syllabic_score
        coh_gate = 0.20 + 0.80 * coh_score
        spectral_cue = 0.45 * speech_dom + 0.35 * formant_score + 0.20 * syllabic_score

        raw_dlg_conf = (
            active_gate
            * spectral_cue
            * syllabic_gate
            * coh_gate
            * (1.0 - 0.45 * transient_frame)
        )
        dlg_conf_frame = uniform_filter(np.clip(raw_dlg_conf * 1.55, 0.0, 1.0), size=7, mode="nearest")
        dlg_conf_frame = np.clip(dlg_conf_frame, 0.0, 1.0)

        # Soft TF stem scores before normalization
        coherent_prior = 0.65 * coherence + 0.35 * center_ratio
        dlg_score = (
            speech_band
            * (0.25 + 0.75 * dlg_conf_frame[None, :])
            * (0.55 * coherent_prior + 0.45 * tonal_ratio)
            * (1.0 - 0.70 * low_rumble)
        )

        # Effects score: transients + low rumble + diffuse/percussive content
        diffuse_score = 1.0 - coherence
        sfx_score = (
            0.40 * (1.0 - tonal_ratio)
            + 0.30 * transient_frame[None, :]
            + 0.20 * diffuse_score
            + 0.25 * low_rumble * (0.4 + 0.6 * transient_frame[None, :])
        )

        # Music score: sustained tonal content not claimed by dialogue or transients
        music_score = (
            tonal_ratio
            * (1.0 - 0.45 * speech_band * dlg_conf_frame[None, :])
            * (0.55 + 0.45 * (1.0 - transient_frame[None, :]))
            + 0.20 * low_rumble * tonal_ratio
        )

        # Smooth TF masks gently to eliminate musical-noise chatter
        dlg_score = uniform_filter(np.maximum(dlg_score, 1e-4), size=(3, 5), mode="nearest")
        music_score = uniform_filter(np.maximum(music_score, 1e-4), size=(3, 5), mode="nearest")
        sfx_score = uniform_filter(np.maximum(sfx_score, 1e-4), size=(3, 5), mode="nearest")

        total_score = dlg_score + music_score + sfx_score + _EPS
        m_dlg = dlg_score / total_score
        m_music = music_score / total_score
        m_sfx = sfx_score / total_score

        # Reconstruct stereo stems via exact-summed masks
        dlg_st = self._istft_stereo(m_dlg * z_l, m_dlg * z_r, sr, n_fft, noverlap, n_samples)
        music_st = self._istft_stereo(m_music * z_l, m_music * z_r, sr, n_fft, noverlap, n_samples)
        # Residual guarantees exact reconstruction: dialogue + music + effects == input
        sfx_st = samples - dlg_st - music_st

        # Interpolate frame envelopes to sample resolution
        sample_idx = np.arange(n_samples, dtype=np.float64) / float(sr)
        dlg_conf_samples = np.interp(sample_idx, times, dlg_conf_frame)
        transient_samples = np.interp(sample_idx, times, transient_frame)

        return SeparationResult(
            dialogue=dlg_st,
            music=music_st,
            effects=sfx_st,
            dialogue_confidence=np.clip(dlg_conf_samples, 0.0, 1.0),
            transient_risk=np.clip(transient_samples, 0.0, 1.0),
            separator_id=self.separator_id,
            metadata={
                "mean_dialogue_confidence": float(np.mean(dlg_conf_samples)),
                "peak_transient_risk": float(np.max(transient_samples)),
            },
        )

    @staticmethod
    def _speech_band_weight(freqs: np.ndarray) -> np.ndarray:
        """Smooth spectral weight peaking across human speech formants (220 Hz - 4.0 kHz)."""
        low_rise = np.clip((freqs - 90.0) / 180.0, 0.0, 1.0)
        high_fall = 1.0 / (1.0 + (freqs / 4300.0) ** 4)
        return np.sin(0.5 * np.pi * low_rise) ** 2 * high_fall

    @staticmethod
    def _istft_stereo(
        z_l: np.ndarray,
        z_r: np.ndarray,
        sr: int,
        n_fft: int,
        noverlap: int,
        target_len: int,
    ) -> np.ndarray:
        _, out_l = istft(
            z_l,
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=noverlap,
            boundary=True,
        )
        _, out_r = istft(
            z_r,
            fs=sr,
            window="hann",
            nperseg=n_fft,
            noverlap=noverlap,
            boundary=True,
        )
        out = np.column_stack((out_l[:target_len], out_r[:target_len]))
        if out.shape[0] < target_len:
            pad = np.zeros((target_len - out.shape[0], 2), dtype=np.float64)
            out = np.vstack((out, pad))
        return out


class ModelTestRegistry:
    """Registry of available source separators for the offline laboratory."""

    def __init__(self, include_optional: bool = True) -> None:
        self._separators: dict[str, SourceSeparator] = {}
        self.register(DspBaselineSeparator())
        if include_optional:
            self._register_optional()

    def _register_optional(self) -> None:
        """Register locally installed model adapters for laboratory evaluation only."""
        try:
            from .model_adapters import DeepFilterNet3Separator, GtcrnOnnxSeparator

            try:
                self.register(DeepFilterNet3Separator())
            except Exception:
                pass
            try:
                self.register(GtcrnOnnxSeparator())
            except Exception:
                pass
        except Exception:
            pass

    def register(self, separator: SourceSeparator) -> None:
        self._separators[separator.separator_id] = separator

    def get(self, separator_id: str) -> SourceSeparator:
        if separator_id not in self._separators:
            valid = ", ".join(self._separators.keys())
            raise ValueError(f"Separator '{separator_id}' not registered. Available: {valid}")
        return self._separators[separator_id]

    def list_ids(self) -> list[str]:
        return list(self._separators.keys())
