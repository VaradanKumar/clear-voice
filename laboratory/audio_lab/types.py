"""Core data types for the ClearVoice Offline Audio Laboratory."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class AudioBuffer:
    """Stereo float64 audio buffer normalized to [-1.0, 1.0]."""

    samples: np.ndarray
    sample_rate: int
    source_channels: int = 2
    source_sample_width: int = 2

    def __post_init__(self) -> None:
        if self.samples.ndim != 2 or self.samples.shape[1] != 2:
            raise ValueError(f"Expected stereo shape (N, 2), got {self.samples.shape}")
        if self.sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {self.sample_rate}")

    @property
    def num_frames(self) -> int:
        """Number of stereo audio frames."""
        return int(self.samples.shape[0])

    @property
    def duration_sec(self) -> float:
        """Duration in seconds."""
        return float(self.samples.shape[0]) / float(self.sample_rate)


@dataclass(frozen=True)
class ModeProfile:
    """Parameter profile driving the shared ClearVoice DSP engine."""

    mode_id: str
    display_name: str
    description: str
    # Dialogue enhancement
    dialogue_highpass_hz: float
    dialogue_presence_db: float
    dialogue_presence_hz: float
    dialogue_upward_threshold_db: float
    dialogue_upward_ratio: float
    dialogue_upward_max_boost_db: float
    dialogue_makeup_db: float
    # Adaptive music & effects management (never mutes non-dialogue)
    dialogue_duck_sensitivity: float
    music_duck_max_db: float
    effects_duck_max_db: float
    duck_attack_ms: float
    duck_hold_ms: float
    duck_release_ms: float
    dry_safety_blend: float
    # Dynamic-range compression
    comp_threshold_db: float
    comp_ratio: float
    comp_knee_db: float
    comp_attack_ms: float
    comp_release_ms: float
    # Loudness & true-peak limiter
    target_lufs: float
    max_makeup_gain_db: float
    limiter_ceiling_dbtp: float
    limiter_lookahead_ms: float
    limiter_release_ms: float


@dataclass(frozen=True)
class SeparationResult:
    """Three-stem separation output plus frame-aligned control envelopes."""

    dialogue: np.ndarray
    music: np.ndarray
    effects: np.ndarray
    dialogue_confidence: np.ndarray
    transient_risk: np.ndarray
    separator_id: str
    metadata: dict[str, float | str] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioMetrics:
    """Objective loudness, peak, stereo, and dialogue/background measurements."""

    duration_sec: float
    sample_rate: int
    channels: int
    sample_peak_dbfs: float
    true_peak_dbtp: float
    rms_dbfs: float
    integrated_lufs: float
    short_term_lufs_max: float
    short_term_lufs_min: float
    loudness_range_lu: float
    crest_factor_db: float
    clipped_samples: int
    dialogue_activity_pct: float
    dialogue_to_background_db: float
    stereo_correlation: float


@dataclass(frozen=True)
class ProcessingResult:
    """Full result returned by the ClearVoice processing pipeline."""

    input_audio: AudioBuffer
    output_audio: AudioBuffer
    input_metrics: AudioMetrics
    output_metrics: AudioMetrics
    separation: SeparationResult
    processing_time_sec: float
    realtime_factor: float
    mode_id: str
    strength: float
    separator_id: str
    stage_timings_ms: dict[str, float]
