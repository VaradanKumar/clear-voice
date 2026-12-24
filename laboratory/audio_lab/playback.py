"""Real-time A/B stereo WAV playback helper for the Offline Audio Laboratory."""

from __future__ import annotations

import threading
import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional headless fallback
    sd = None  # type: ignore[assignment]


class ABPlayer:
    """Thread-safe OutputStream player supporting instant Original/Enhanced A/B switching."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._original: np.ndarray | None = None
        self._enhanced: np.ndarray | None = None
        self._sample_rate: int = 48000
        self._active_source: str = "original"
        self._cursor: int = 0
        self._playing: bool = False
        self._stream: object | None = None

    @property
    def is_available(self) -> bool:
        return sd is not None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def active_source(self) -> str:
        with self._lock:
            return self._active_source

    @property
    def position_seconds(self) -> float:
        with self._lock:
            return float(self._cursor) / float(max(1, self._sample_rate))

    def set_buffers(
        self,
        original: np.ndarray,
        enhanced: np.ndarray | None,
        sample_rate: int,
    ) -> None:
        """Load original and optional enhanced float buffers for synchronized A/B playback."""
        with self._lock:
            self._original = np.asarray(original, dtype=np.float32)
            self._enhanced = np.asarray(enhanced, dtype=np.float32) if enhanced is not None else None
            self._sample_rate = sample_rate
            if self._cursor >= self._original.shape[0]:
                self._cursor = 0

    def switch_source(self, source: str) -> str:
        """Switch seamlessly between 'original' and 'enhanced' at the current cursor."""
        if source not in ("original", "enhanced"):
            raise ValueError(f"Invalid A/B source: {source}")
        with self._lock:
            if source == "enhanced" and self._enhanced is None:
                return self._active_source
            self._active_source = source
            return self._active_source

    def toggle_ab(self) -> str:
        """Toggle between 'original' and 'enhanced' without restarting playback."""
        with self._lock:
            if self._active_source == "original" and self._enhanced is not None:
                self._active_source = "enhanced"
            else:
                self._active_source = "original"
            return self._active_source

    def play(self, source: str = "original", restart: bool = False) -> None:
        """Start or resume playback on the default audio output device."""
        if sd is None:
            raise RuntimeError("sounddevice is unavailable in this Python environment.")

        self.stop()
        with self._lock:
            if self._original is None:
                raise RuntimeError("No audio buffer loaded.")
            if source == "enhanced" and self._enhanced is None:
                raise RuntimeError("Enhanced audio has not been processed yet.")
            self._active_source = source
            if restart or self._cursor >= self._original.shape[0]:
                self._cursor = 0
            sr = self._sample_rate
            self._playing = True

        def _callback(outdata: np.ndarray, frames: int, _time_info: object, _status: object) -> None:
            with self._lock:
                if not self._playing or self._original is None:
                    outdata.fill(0.0)
                    raise sd.CallbackStop()

                buf = self._enhanced if (self._active_source == "enhanced" and self._enhanced is not None) else self._original
                end = min(self._cursor + frames, buf.shape[0])
                avail = end - self._cursor
                if avail > 0:
                    outdata[:avail] = buf[self._cursor : end]
                if avail < frames:
                    outdata[avail:].fill(0.0)
                    self._cursor = 0
                    self._playing = False
                    raise sd.CallbackStop()
                self._cursor = end

        stream = sd.OutputStream(
            samplerate=sr,
            channels=2,
            dtype="float32",
            blocksize=1024,
            callback=_callback,
        )
        with self._lock:
            self._stream = stream
        stream.start()

    def stop(self) -> None:
        """Stop playback cleanly and reset cursor to start."""
        stream = None
        with self._lock:
            self._playing = False
            self._cursor = 0
            stream = self._stream
            self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
