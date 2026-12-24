"""Unit tests for WAV PCM I/O and stereo normalization."""

from pathlib import Path
import numpy as np

from laboratory.audio_lab.wav_io import inspect_wav, read_wav, write_wav


def test_wav_16bit_and_24bit_roundtrip(tmp_path: Path) -> None:
    sr = 48000
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
    stereo = np.column_stack((0.5 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 660 * t)))

    for width, tol in ((2, 1e-4), (3, 1e-6)):
        wav_path = tmp_path / f"test_{width}.wav"
        write_wav(wav_path, stereo, sample_rate=sr, sample_width=width)
        meta = inspect_wav(wav_path)
        assert meta.sample_rate == sr
        assert meta.channels == 2
        assert meta.sample_width_bytes == width

        loaded = read_wav(wav_path)
        assert loaded.samples.shape == stereo.shape
        assert np.max(np.abs(loaded.samples - stereo)) < tol


def test_mono_wav_expands_to_stereo(tmp_path: Path) -> None:
    import wave

    sr = 48000
    mono = (0.4 * np.sin(2 * np.pi * 300 * np.linspace(0, 0.1, 4800)) * 32767.0).astype("<i2")
    wav_path = tmp_path / "mono.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(mono.tobytes())

    loaded = read_wav(wav_path)
    assert loaded.source_channels == 1
    assert loaded.samples.shape == (4800, 2)
    assert np.allclose(loaded.samples[:, 0], loaded.samples[:, 1])
