"""Pure-Python + NumPy WAV PCM I/O without extra codec dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import wave
import numpy as np

from .types import AudioBuffer


@dataclass(frozen=True)
class WavMetadata:
    """Header metadata inspected from a WAV file."""

    path: Path
    sample_rate: int
    channels: int
    sample_width_bytes: int
    num_frames: int
    duration_sec: float


def _decode_pcm_bytes(raw: bytes, sample_width: int, channels: int) -> np.ndarray:
    """Decode little-endian signed PCM bytes (8/16/24/32-bit) to float64 in [-1, 1]."""
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        normalized = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        normalized = data / 32768.0
    elif sample_width == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        normalized = signed.astype(np.float64) / 8388608.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        normalized = data / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV PCM sample width: {sample_width} bytes")

    frames = normalized.reshape(-1, channels)
    return np.clip(frames, -1.0, 1.0)


def _read_ieee_float_wav(path: Path) -> tuple[np.ndarray, int, int, int]:
    """Fallback reader for IEEE float32/float64 WAV chunks if wave module rejects format tag 3."""
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"Not a valid RIFF/WAVE file: {path}")

        fmt_tag = None
        channels = 0
        sample_rate = 0
        bits_per_sample = 0
        data_bytes = b""

        while True:
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
            payload = f.read(chunk_size)
            if chunk_size % 2 == 1:
                f.read(1)
            if chunk_id == b"fmt ":
                fmt_tag, channels, sample_rate, _, _, bits_per_sample = struct.unpack(
                    "<HHIIHH", payload[:16]
                )
            elif chunk_id == b"data":
                data_bytes = payload

        if fmt_tag != 3:
            raise ValueError(f"Unsupported WAV format tag {fmt_tag} in {path}")
        if bits_per_sample == 32:
            arr = np.frombuffer(data_bytes, dtype="<f4").astype(np.float64)
        elif bits_per_sample == 64:
            arr = np.frombuffer(data_bytes, dtype="<f8").astype(np.float64)
        else:
            raise ValueError(f"Unsupported IEEE float bit depth: {bits_per_sample}")

        return arr.reshape(-1, channels), sample_rate, channels, bits_per_sample // 8


def to_stereo(samples: np.ndarray) -> np.ndarray:
    """Convert mono or multichannel audio to stereo (N, 2) without discarding L/R image."""
    if samples.ndim == 1:
        return np.column_stack((samples, samples))
    channels = samples.shape[1]
    if channels == 2:
        return samples.copy()
    if channels == 1:
        return np.repeat(samples, 2, axis=1)
    if channels >= 6:
        # Basic 5.1/7.1 downmix fallback for lab inspection while warning stereo is primary
        left = samples[:, 0] + 0.7071 * samples[:, 2] + 0.7071 * samples[:, 4]
        right = samples[:, 1] + 0.7071 * samples[:, 2] + 0.7071 * samples[:, 5]
        downmix = np.column_stack((left, right))
        peak = float(np.max(np.abs(downmix)))
        return downmix / peak if peak > 1.0 else downmix
    return samples[:, :2].copy()


def inspect_wav(path: str | Path) -> WavMetadata:
    """Inspect WAV metadata without loading full float conversion if PCM."""
    wav_path = Path(path)
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            num_frames = wf.getnframes()
        return WavMetadata(
            path=wav_path,
            sample_rate=sample_rate,
            channels=channels,
            sample_width_bytes=sample_width,
            num_frames=num_frames,
            duration_sec=float(num_frames) / float(sample_rate),
        )
    except wave.Error:
        arr, sample_rate, channels, sample_width = _read_ieee_float_wav(wav_path)
        return WavMetadata(
            path=wav_path,
            sample_rate=sample_rate,
            channels=channels,
            sample_width_bytes=sample_width,
            num_frames=int(arr.shape[0]),
            duration_sec=float(arr.shape[0]) / float(sample_rate),
        )


def read_wav(path: str | Path) -> AudioBuffer:
    """Read a WAV file into a normalized stereo float64 AudioBuffer."""
    wav_path = Path(path)
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            num_frames = wf.getnframes()
            raw = wf.readframes(num_frames)
        decoded = _decode_pcm_bytes(raw, sample_width, channels)
    except wave.Error:
        decoded, sample_rate, channels, sample_width = _read_ieee_float_wav(wav_path)

    stereo = to_stereo(decoded).astype(np.float64, copy=False)
    return AudioBuffer(
        samples=stereo,
        sample_rate=sample_rate,
        source_channels=channels,
        source_sample_width=sample_width,
    )


def write_wav(
    path: str | Path,
    audio: AudioBuffer | np.ndarray,
    sample_rate: int | None = None,
    sample_width: int = 2,
) -> Path:
    """Write stereo float audio as uncompressed PCM WAV (16-bit or 24-bit)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(audio, AudioBuffer):
        samples = audio.samples
        sr = audio.sample_rate
    else:
        if sample_rate is None:
            raise ValueError("sample_rate is required when passing a raw ndarray")
        samples = to_stereo(np.asarray(audio, dtype=np.float64))
        sr = sample_rate

    clipped = np.clip(samples, -1.0, 1.0)
    if sample_width == 2:
        scaled = np.round(clipped * 32767.0).astype("<i2")
        raw = scaled.tobytes()
    elif sample_width == 3:
        scaled = np.round(clipped * 8388607.0).astype(np.int32)
        flat = scaled.reshape(-1)
        b0 = (flat & 0xFF).astype(np.uint8)
        b1 = ((flat >> 8) & 0xFF).astype(np.uint8)
        b2 = ((flat >> 16) & 0xFF).astype(np.uint8)
        raw = np.column_stack((b0, b1, b2)).tobytes()
    else:
        raise ValueError(f"Unsupported output PCM width: {sample_width} bytes")

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(sample_width)
        wf.setframerate(sr)
        wf.writeframes(raw)

    return out_path
