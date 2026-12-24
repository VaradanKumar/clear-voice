"""AI model separator adapters (DeepFilterNet3 and GTCRN ONNX) for Milestone 2 benchmarking."""

from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import get_window, istft, resample_poly, stft

from .types import AudioBuffer, SeparationResult
from .separator import SourceSeparator


_EPS = 1e-12
_DEFAULT_GTCRN_PATH = Path("laboratory/model_benchmarks/weights/gtcrn_simple.onnx")


def _split_residual_music_effects(
    z_l: np.ndarray,
    z_r: np.ndarray,
    freqs: np.ndarray,
    m_dlg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split non-dialogue energy smoothly into music vs effects masks summing to (1 - m_dlg)."""
    mag_avg = np.sqrt(0.5 * (np.abs(z_l) ** 2 + np.abs(z_r) ** 2) + _EPS)
    tonal_mag = uniform_filter(mag_avg, size=(1, 9), mode="nearest")
    percussive_mag = uniform_filter(mag_avg, size=(9, 1), mode="nearest")
    tonal_ratio = (tonal_mag**2) / (tonal_mag**2 + percussive_mag**2 + _EPS)

    cross = np.abs(z_l * np.conj(z_r))
    coherence = np.clip(cross / (np.abs(z_l) * np.abs(z_r) + _EPS), 0.0, 1.0)
    low_rumble = np.exp(-0.5 * (freqs / 110.0) ** 2)[:, None]

    rem = np.maximum(0.0, 1.0 - m_dlg)
    music_weight = np.clip(0.65 * tonal_ratio + 0.35 * (1.0 - 0.5 * low_rumble), 0.05, 0.95)
    sfx_weight = np.clip(0.55 * (1.0 - tonal_ratio) + 0.25 * (1.0 - coherence) + 0.20 * low_rumble, 0.05, 0.95)
    norm = music_weight + sfx_weight + _EPS
    return rem * (music_weight / norm), rem * (sfx_weight / norm)


def _apply_stereo_ratio_mask(
    samples: np.ndarray,
    sr: int,
    m_dlg: np.ndarray,
    freqs: np.ndarray,
    n_fft: int,
    noverlap: int,
    z_l: np.ndarray,
    z_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct phase-intact stereo stems with exact energy conservation."""
    n_samples = samples.shape[0]
    m_music, m_sfx = _split_residual_music_effects(z_l, z_r, freqs, m_dlg)
    _ = m_sfx  # residual computed directly in time domain for exact conservation

    _, d_l = istft(m_dlg * z_l, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary=True)
    _, d_r = istft(m_dlg * z_r, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary=True)
    _, mu_l = istft(m_music * z_l, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary=True)
    _, mu_r = istft(m_music * z_r, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary=True)

    dlg = np.column_stack((d_l[:n_samples], d_r[:n_samples]))
    mus = np.column_stack((mu_l[:n_samples], mu_r[:n_samples]))
    sfx = samples - dlg - mus
    return dlg, mus, sfx


class DeepFilterNet3Separator(SourceSeparator):
    """DeepFilterNet3 (MIT / Apache-2.0) adapter using native 48 kHz C/ONNX runtime."""

    separator_id = "deepfilternet3"
    display_name = "DeepFilterNet3 (48 kHz C/ONNX Sidechain Mask)"
    lookahead_ms = 30.0  # 3 x 10 ms frames measured delay (1440 samples @ 48 kHz)

    def __init__(self) -> None:
        import deepfilternet_slim as df

        self._df = df
        self._lib = df.load_library()
        self._lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.c_char_p]
        self._lib.df_create.restype = ctypes.c_void_p
        self._lib.df_get_frame_length.argtypes = [ctypes.c_void_p]
        self._lib.df_get_frame_length.restype = ctypes.c_size_t
        self._lib.df_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.df_process_frame.restype = ctypes.c_float
        self._lib.df_free.argtypes = [ctypes.c_void_p]
        self._model_bytes = str(df.model_path()).encode("utf-8")

    def separate(self, audio: AudioBuffer) -> SeparationResult:
        samples = audio.samples
        sr = audio.sample_rate
        n_samples = samples.shape[0]
        if n_samples == 0:
            empty = np.zeros_like(samples)
            z = np.zeros((0,), dtype=np.float64)
            return SeparationResult(empty, empty, empty, z, z, self.separator_id)

        mid = (0.5 * (samples[:, 0] + samples[:, 1])).astype(np.float64)
        if sr != 48000:
            mid_48k = resample_poly(mid, 48000, sr).astype(np.float32)
        else:
            mid_48k = mid.astype(np.float32)

        st = self._lib.df_create(self._model_bytes, ctypes.c_float(100.0), None)
        try:
            hop = int(self._lib.df_get_frame_length(st))
            delay = 3 * hop  # 1440 samples @ 48 kHz (2 lookahead + 1 hop)
            padded = np.pad(mid_48k, (0, delay + hop), mode="constant")
            n_frames = len(padded) // hop

            enh_buf = np.zeros(n_frames * hop, dtype=np.float32)
            lsnr_frames = np.zeros(n_frames, dtype=np.float64)
            in_frame = np.zeros(hop, dtype=np.float32)
            out_frame = np.zeros(hop, dtype=np.float32)

            for idx in range(n_frames):
                in_frame[:] = padded[idx * hop : (idx + 1) * hop]
                lsnr = self._lib.df_process_frame(
                    st,
                    in_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                enh_buf[idx * hop : (idx + 1) * hop] = out_frame
                lsnr_frames[idx] = float(lsnr)
        finally:
            self._lib.df_free(st)

        # Align delayed output back to sample 0
        aligned_48k = enh_buf[delay : delay + len(mid_48k)].astype(np.float64)
        if sr != 48000:
            enh_mid = resample_poly(aligned_48k, sr, 48000)[:n_samples]
        else:
            enh_mid = aligned_48k[:n_samples]

        # Shift LSNR frame sequence back by 3 frames to align with sample 0
        lsnr_aligned = np.roll(lsnr_frames, -3)
        lsnr_aligned[-3:] = lsnr_aligned[-4] if len(lsnr_aligned) > 3 else -15.0
        t_lsnr = np.arange(len(lsnr_aligned), dtype=np.float64) * (float(hop) / 48000.0)
        t_samples = np.arange(n_samples, dtype=np.float64) / float(sr)
        lsnr_samples = np.interp(t_samples, t_lsnr, lsnr_aligned)

        # Convert DeepFilterNet LSNR (dB) -> smooth [0, 1] dialogue confidence
        dlg_conf = np.clip(1.0 / (1.0 + np.exp(-(lsnr_samples + 1.0) / 4.5)), 0.0, 1.0)

        # Compute full-band soft Wiener mask from enhanced mid vs original mid
        n_fft = 2048
        hop_stft = 512
        noverlap = n_fft - hop_stft
        freqs, times, z_l = stft(samples[:, 0], fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary="zeros")
        _, _, z_r = stft(samples[:, 1], fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary="zeros")
        _, _, z_mid = stft(mid, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary="zeros")
        _, _, z_enh = stft(enh_mid, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary="zeros")

        ratio = np.abs(z_enh) / (np.abs(z_mid) + 1e-6)
        m_dlg = uniform_filter(np.clip(ratio, 0.02, 1.0), size=(3, 5), mode="nearest")

        # Keep transient explosion indicator from input flux
        mag_tot = np.sqrt(0.5 * (np.abs(z_l) ** 2 + np.abs(z_r) ** 2))
        flux = np.sum(np.maximum(0.0, np.diff(mag_tot, axis=1, prepend=mag_tot[:, :1])), axis=0) / (
            np.sum(mag_tot, axis=0) + _EPS
        )
        transient_samples = np.interp(t_samples, times, np.clip((flux - 0.14) / 0.35, 0.0, 1.0))

        dlg, mus, sfx = _apply_stereo_ratio_mask(samples, sr, m_dlg, freqs, n_fft, noverlap, z_l, z_r)
        return SeparationResult(
            dialogue=dlg,
            music=mus,
            effects=sfx,
            dialogue_confidence=dlg_conf,
            transient_risk=np.clip(transient_samples, 0.0, 1.0),
            separator_id=self.separator_id,
            metadata={
                "mean_lsnr_db": float(np.mean(lsnr_samples)),
                "mean_dialogue_confidence": float(np.mean(dlg_conf)),
                "peak_transient_risk": float(np.max(transient_samples)),
                "lookahead_ms": self.lookahead_ms,
            },
        )


class GtcrnOnnxSeparator(SourceSeparator):
    """GTCRN (MIT, Xiaobin-Rong/gtcrn) streaming ONNX adapter at 16 kHz -> 48 kHz stereo mask."""

    separator_id = "gtcrn_onnx"
    display_name = "GTCRN Streaming ONNX (16 kHz -> 48 kHz Mask)"
    lookahead_ms = 32.0  # 512-sample STFT window @ 16 kHz (16 ms hop, 32 ms window)

    def __init__(self, model_path: Path = _DEFAULT_GTCRN_PATH) -> None:
        import onnxruntime as ort

        if not model_path.is_file():
            raise FileNotFoundError(f"GTCRN ONNX model not found at {model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def separate(self, audio: AudioBuffer) -> SeparationResult:
        samples = audio.samples
        sr = audio.sample_rate
        n_samples = samples.shape[0]
        if n_samples == 0:
            empty = np.zeros_like(samples)
            z = np.zeros((0,), dtype=np.float64)
            return SeparationResult(empty, empty, empty, z, z, self.separator_id)

        mid = (0.5 * (samples[:, 0] + samples[:, 1])).astype(np.float64)
        mid_16k = resample_poly(mid, 16000, sr) if sr != 16000 else mid

        win_16 = np.sqrt(get_window("hann", 512, fftbins=True))
        win_sum = float(np.sum(win_16))
        f16, t16, z16_norm = stft(
            mid_16k,
            fs=16000,
            window=win_16,
            nperseg=512,
            noverlap=256,
            boundary="zeros",
            padded=True,
        )
        # torch.stft used by GTCRN does not divide by sum(window)
        z16 = z16_norm * win_sum

        n_frames = z16.shape[1]
        conv_cache = np.zeros((2, 1, 16, 16, 33), dtype=np.float32)
        tra_cache = np.zeros((2, 3, 1, 1, 16), dtype=np.float32)
        inter_cache = np.zeros((2, 1, 33, 16), dtype=np.float32)

        enh_spec = np.empty_like(z16)
        spec_ri = np.stack((z16.real, z16.imag), axis=-1).astype(np.float32)  # (257, T, 2)

        for t_idx in range(n_frames):
            frame_in = spec_ri[:, t_idx : t_idx + 1, :][None, ...]  # (1, 257, 1, 2)
            out_i, conv_cache, tra_cache, inter_cache = self._sess.run(
                None,
                {
                    "mix": frame_in,
                    "conv_cache": conv_cache,
                    "tra_cache": tra_cache,
                    "inter_cache": inter_cache,
                },
            )
            enh_spec[:, t_idx] = out_i[0, :, 0, 0] + 1j * out_i[0, :, 0, 1]

        # Compute 16 kHz soft ratio mask and map cleanly onto 48 kHz STFT grid
        ratio_16 = np.clip(np.abs(enh_spec) / (np.abs(z16) + 1e-6), 0.02, 1.0)

        n_fft = 2048
        hop_stft = 512
        noverlap = n_fft - hop_stft
        freqs, times, z_l = stft(samples[:, 0], fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary="zeros")
        _, _, z_r = stft(samples[:, 1], fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary="zeros")

        # Interpolate 16 kHz ratio mask (0..8 kHz) onto full-band STFT (freqs, times)
        ratio_t = np.empty((f16.size, times.size), dtype=np.float64)
        for k in range(f16.size):
            ratio_t[k] = np.interp(times, t16, ratio_16[k])

        m_dlg = np.empty((freqs.size, times.size), dtype=np.float64)
        for ti in range(times.size):
            m_dlg[:, ti] = np.interp(freqs, f16, ratio_t[:, ti], right=0.10)
        # Taper softly above 7.5 kHz since GTCRN covers 0-8 kHz speech band
        hf_taper = 1.0 / (1.0 + (freqs / 7800.0) ** 4)
        m_dlg = uniform_filter(np.clip(m_dlg * hf_taper[:, None], 0.02, 1.0), size=(3, 5), mode="nearest")

        # Frame dialogue confidence from normalized speech-band power (Parseval RMS)
        sb16 = (f16 >= 220.0) & (f16 <= 3800.0)
        enh_norm = enh_spec[sb16] / win_sum
        mix_norm = z16_norm[sb16]
        enh_e = np.sum(np.abs(enh_norm) ** 2, axis=0)
        mix_e = np.sum(np.abs(mix_norm) ** 2, axis=0) + _EPS
        band_rms_db = 10.0 * np.log10(2.0 * enh_e + _EPS)
        active_gate = np.clip((band_rms_db - (-46.0)) / 18.0, 0.0, 1.0)
        conf_16 = active_gate * np.clip(np.sqrt(enh_e / mix_e) * 1.15, 0.0, 1.0)

        t_samples = np.arange(n_samples, dtype=np.float64) / float(sr)
        dlg_conf = np.clip(np.interp(t_samples, t16, conf_16), 0.0, 1.0)

        mag_tot = np.sqrt(0.5 * (np.abs(z_l) ** 2 + np.abs(z_r) ** 2))
        flux = np.sum(np.maximum(0.0, np.diff(mag_tot, axis=1, prepend=mag_tot[:, :1])), axis=0) / (
            np.sum(mag_tot, axis=0) + _EPS
        )
        transient_samples = np.interp(t_samples, times, np.clip((flux - 0.14) / 0.35, 0.0, 1.0))

        dlg, mus, sfx = _apply_stereo_ratio_mask(samples, sr, m_dlg, freqs, n_fft, noverlap, z_l, z_r)
        return SeparationResult(
            dialogue=dlg,
            music=mus,
            effects=sfx,
            dialogue_confidence=dlg_conf,
            transient_risk=np.clip(transient_samples, 0.0, 1.0),
            separator_id=self.separator_id,
            metadata={
                "mean_dialogue_confidence": float(np.mean(dlg_conf)),
                "peak_transient_risk": float(np.max(transient_samples)),
                "lookahead_ms": self.lookahead_ms,
            },
        )
