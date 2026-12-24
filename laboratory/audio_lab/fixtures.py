"""Deterministic MIT/CC0 synthetic movie-soundtrack test fixtures (10 scenarios)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt

from .types import AudioBuffer
from .wav_io import write_wav


@dataclass(frozen=True)
class FixtureSpec:
    """Metadata and ground-truth stems for a synthetic test fixture."""

    scenario_id: str
    title: str
    description: str
    mix: AudioBuffer
    dialogue_stem: np.ndarray
    music_stem: np.ndarray
    effects_stem: np.ndarray


SCENARIO_IDS: tuple[str, ...] = (
    "01_quiet_dialogue_under_music",
    "02_quiet_dialogue_under_action_effects",
    "03_dialogue_under_explosions_and_gunfire",
    "04_sudden_loud_explosions_no_dialogue",
    "05_music_only_scene",
    "06_effects_only_scene",
    "07_quiet_scene",
    "08_overlapping_dialogue_and_effects",
    "09_stereo_dialogue_and_panning",
    "10_sudden_scene_transitions",
)


def _pan_stereo(mono: np.ndarray, pan: float | np.ndarray) -> np.ndarray:
    """Constant-power stereo panning where pan in [-1.0 (L), +1.0 (R)]."""
    angle = (np.asarray(pan, dtype=np.float64) + 1.0) * (np.pi / 4.0)
    return np.column_stack((mono * np.cos(angle), mono * np.sin(angle)))


def _synth_dialogue(
    duration_sec: float,
    sr: int,
    rng: np.random.Generator,
    level_lin: float = 0.14,
    pan: float | np.ndarray = 0.0,
    active_windows: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Synthesize speech-like harmonic formants + syllabic cadence + consonants."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Natural pitch contour (125-175 Hz)
    f0 = 142.0 + 20.0 * np.sin(2.0 * np.pi * 0.45 * t) + 8.0 * np.sin(2.0 * np.pi * 1.1 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)

    # Rich glottal harmonic stack
    glottal = np.zeros(n, dtype=np.float64)
    for k in range(1, 14):
        glottal += (1.0 / (k**1.15)) * np.sin(k * phase)

    # Formant shaping (F1 ~ 550 Hz, F2 ~ 1650 Hz, F3 ~ 2800 Hz)
    f1_sos = butter(2, [340.0, 820.0], btype="bandpass", fs=sr, output="sos")
    f2_sos = butter(2, [1150.0, 2350.0], btype="bandpass", fs=sr, output="sos")
    f3_sos = butter(2, [2400.0, 3500.0], btype="bandpass", fs=sr, output="sos")
    voiced = 0.55 * sosfilt(f1_sos, glottal) + 0.35 * sosfilt(f2_sos, glottal) + 0.18 * sosfilt(f3_sos, glottal)

    # Syllabic amplitude envelope (~4.2 Hz syllables with natural phrasing pauses)
    syl = np.maximum(0.0, np.sin(2.0 * np.pi * 4.1 * t + 0.3)) ** 1.4
    phrase = np.clip(0.55 + 0.55 * np.sin(2.0 * np.pi * 0.32 * t + 0.8), 0.0, 1.0)
    env = syl * (phrase > 0.25)

    # Light consonant fricatives at syllable onsets
    noise = rng.standard_normal(n)
    fric_sos = butter(2, [2800.0, 5800.0], btype="bandpass", fs=sr, output="sos")
    fric = sosfilt(fric_sos, noise) * (np.maximum(0.0, np.sin(2.0 * np.pi * 8.2 * t)) ** 6) * 0.18

    mono = voiced * env + fric * (phrase > 0.25)

    if active_windows is not None:
        win_mask = np.zeros(n, dtype=np.float64)
        fade = max(1, int(0.025 * sr))
        for start_s, end_s in active_windows:
            s = max(0, int(start_s * sr))
            e = min(n, int(end_s * sr))
            if e > s:
                win_mask[s:e] = 1.0
                fl = min(fade, (e - s) // 2)
                if fl > 0:
                    win_mask[s : s + fl] = np.linspace(0.0, 1.0, fl)
                    win_mask[e - fl : e] = np.linspace(1.0, 0.0, fl)
        mono *= win_mask

    peak = float(np.max(np.abs(mono))) + 1e-12
    mono = (mono / peak) * level_lin
    return _pan_stereo(mono, pan)


def _synth_music(
    duration_sec: float,
    sr: int,
    rng: np.random.Generator,
    level_lin: float = 0.25,
) -> np.ndarray:
    """Synthesize wide stereo orchestral/cinematic pad + bass accompaniment."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Minor cinematic chord progression (A minor -> F -> C -> G)
    chord_roots = [110.0, 87.31, 130.81, 98.0]
    seg = np.floor(t / max(0.5, duration_sec / 4.0)).astype(int) % len(chord_roots)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    for idx, root in enumerate(chord_roots):
        mask = (seg == idx).astype(np.float64)
        # Smooth chord crossfades
        if np.any(mask):
            pad_l = (
                0.55 * np.sin(2.0 * np.pi * root * t)
                + 0.35 * np.sin(2.0 * np.pi * (root * 2.0) * t + 0.4)
                + 0.28 * np.sin(2.0 * np.pi * (root * 2.378) * t + 0.9)
                + 0.24 * np.sin(2.0 * np.pi * (root * 3.004) * t)
            )
            pad_r = (
                0.55 * np.sin(2.0 * np.pi * (root * 1.003) * t + 0.6)
                + 0.35 * np.sin(2.0 * np.pi * (root * 1.996) * t + 1.1)
                + 0.28 * np.sin(2.0 * np.pi * (root * 2.384) * t + 0.2)
                + 0.24 * np.sin(2.0 * np.pi * (root * 2.996) * t + 1.5)
            )
            left += mask * pad_l
            right += mask * pad_r

    # Subtle cinematic shimmer
    shimmer_sos = butter(2, [1400.0, 4800.0], btype="bandpass", fs=sr, output="sos")
    shimmer_l = sosfilt(shimmer_sos, rng.standard_normal(n)) * 0.06
    shimmer_r = sosfilt(shimmer_sos, rng.standard_normal(n)) * 0.06
    stereo = np.column_stack((left + shimmer_l, right + shimmer_r))

    lp_sos = butter(2, 6500.0, btype="lowpass", fs=sr, output="sos")
    stereo = sosfilt(lp_sos, stereo, axis=0)
    peak = float(np.max(np.abs(stereo))) + 1e-12
    return (stereo / peak) * level_lin


def _synth_explosion(
    n_samples: int,
    sr: int,
    rng: np.random.Generator,
    trigger_times_sec: list[float],
    peak_lin: float = 0.88,
) -> np.ndarray:
    """Synthesize high-impact broadband explosions with sub-bass punch."""
    out = np.zeros((n_samples, 2), dtype=np.float64)
    blast_len = int(1.1 * sr)
    t_b = np.arange(blast_len, dtype=np.float64) / float(sr)
    attack = np.minimum(1.0, t_b / 0.006)
    decay = np.exp(-t_b / 0.28)
    env = attack * decay

    sub_freq = 95.0 * np.exp(-t_b / 0.16) + 28.0
    sub_boom = np.sin(2.0 * np.pi * np.cumsum(sub_freq) / float(sr)) * np.exp(-t_b / 0.32)

    low_sos = butter(2, 1800.0, btype="lowpass", fs=sr, output="sos")
    for t0_s in trigger_times_sec:
        start = int(t0_s * sr)
        if start >= n_samples:
            continue
        end = min(n_samples, start + blast_len)
        seg_len = end - start
        n_l = sosfilt(low_sos, rng.standard_normal(blast_len))
        n_r = sosfilt(low_sos, rng.standard_normal(blast_len))
        blast = np.column_stack((0.55 * sub_boom + 0.75 * n_l, 0.55 * sub_boom + 0.75 * n_r)) * env[:, None]
        blast_peak = float(np.max(np.abs(blast))) + 1e-12
        out[start:end] += (blast[:seg_len] / blast_peak) * peak_lin

    return out


def _synth_gunfire(
    n_samples: int,
    sr: int,
    rng: np.random.Generator,
    shot_times_sec: list[float],
    peak_lin: float = 0.75,
) -> np.ndarray:
    """Synthesize sharp impulsive gunfire transients + brief room tail."""
    out = np.zeros((n_samples, 2), dtype=np.float64)
    shot_len = int(0.22 * sr)
    t_s = np.arange(shot_len, dtype=np.float64) / float(sr)
    env = np.minimum(1.0, t_s / 0.0015) * (0.75 * np.exp(-t_s / 0.015) + 0.25 * np.exp(-t_s / 0.07))
    bp_sos = butter(2, [280.0, 7500.0], btype="bandpass", fs=sr, output="sos")

    for t0_s in shot_times_sec:
        start = int(t0_s * sr)
        if start >= n_samples:
            continue
        end = min(n_samples, start + shot_len)
        seg_len = end - start
        c_l = sosfilt(bp_sos, rng.standard_normal(shot_len)) * env
        c_r = sosfilt(bp_sos, rng.standard_normal(shot_len)) * env
        shot = np.column_stack((c_l, c_r))
        shot_peak = float(np.max(np.abs(shot))) + 1e-12
        out[start:end] += (shot[:seg_len] / shot_peak) * peak_lin

    return out


def _synth_ambience(
    duration_sec: float,
    sr: int,
    rng: np.random.Generator,
    level_lin: float = 0.22,
) -> np.ndarray:
    """Synthesize diffuse stereo environmental action rumble / wind / vehicle noise."""
    n = int(round(duration_sec * sr))
    bp_sos = butter(2, [90.0, 2600.0], btype="bandpass", fs=sr, output="sos")
    amb_l = sosfilt(bp_sos, rng.standard_normal(n))
    amb_r = sosfilt(bp_sos, rng.standard_normal(n))
    stereo = np.column_stack((amb_l, amb_r))
    peak = float(np.max(np.abs(stereo))) + 1e-12
    return (stereo / peak) * level_lin


def generate_fixture(scenario_id: str, sample_rate: int = 48000, seed: int = 2026) -> FixtureSpec:
    """Generate a deterministic stereo fixture and ground-truth stems for one scenario."""
    if scenario_id not in SCENARIO_IDS:
        raise ValueError(f"Unknown scenario '{scenario_id}'. Valid: {SCENARIO_IDS}")

    rng = np.random.default_rng(seed + SCENARIO_IDS.index(scenario_id) * 101)
    dur = 6.0
    n = int(round(dur * sample_rate))
    zeros = np.zeros((n, 2), dtype=np.float64)

    if scenario_id == "01_quiet_dialogue_under_music":
        title = "Quiet Dialogue Under Music"
        desc = "Low-level spoken dialogue masked by loud wide-stereo orchestral music."
        dlg = _synth_dialogue(dur, sample_rate, rng, level_lin=0.075, active_windows=[(0.4, 5.6)])
        mus = _synth_music(dur, sample_rate, rng, level_lin=0.34)
        sfx = zeros.copy()

    elif scenario_id == "02_quiet_dialogue_under_action_effects":
        title = "Quiet Dialogue Under Action Effects"
        desc = "Quiet dialogue competing with sustained engine/storm environmental effects."
        dlg = _synth_dialogue(dur, sample_rate, rng, level_lin=0.08, active_windows=[(0.5, 5.5)])
        mus = zeros.copy()
        sfx = _synth_ambience(dur, sample_rate, rng, level_lin=0.34)

    elif scenario_id == "03_dialogue_under_explosions_and_gunfire":
        title = "Dialogue Under Explosions & Gunfire"
        desc = "Speech overlapping sudden loud explosions and rapid gunfire bursts."
        dlg = _synth_dialogue(dur, sample_rate, rng, level_lin=0.11, active_windows=[(0.3, 5.7)])
        mus = _synth_music(dur, sample_rate, rng, level_lin=0.14)
        sfx = _synth_explosion(n, sample_rate, rng, [1.5, 4.1], peak_lin=0.88) + _synth_gunfire(
            n, sample_rate, rng, [0.9, 2.5, 2.75, 3.0, 5.0], peak_lin=0.72
        )

    elif scenario_id == "04_sudden_loud_explosions_no_dialogue":
        title = "Sudden Loud Explosions (No Dialogue)"
        desc = "Quiet ambience interrupted by extreme explosions with zero speech present."
        dlg = zeros.copy()
        mus = zeros.copy()
        sfx = _synth_ambience(dur, sample_rate, rng, level_lin=0.04) + _synth_explosion(
            n, sample_rate, rng, [1.4, 3.8], peak_lin=0.95
        )

    elif scenario_id == "05_music_only_scene":
        title = "Music-Only Scene"
        desc = "Pure stereo score with zero dialogue; must stay natural and un-pumped."
        dlg = zeros.copy()
        mus = _synth_music(dur, sample_rate, rng, level_lin=0.38)
        sfx = zeros.copy()

    elif scenario_id == "06_effects_only_scene":
        title = "Effects-Only Scene"
        desc = "Environmental ambience and gunfire impacts with no dialogue."
        dlg = zeros.copy()
        mus = zeros.copy()
        sfx = _synth_ambience(dur, sample_rate, rng, level_lin=0.22) + _synth_gunfire(
            n, sample_rate, rng, [1.0, 2.2, 3.5, 4.7], peak_lin=0.78
        )

    elif scenario_id == "07_quiet_scene":
        title = "Quiet Scene"
        desc = "Whisper-quiet dialogue and soft ambient bed; noise floor must not explode."
        dlg = _synth_dialogue(dur, sample_rate, rng, level_lin=0.045, active_windows=[(0.8, 2.6), (3.4, 5.2)])
        mus = _synth_music(dur, sample_rate, rng, level_lin=0.025)
        sfx = _synth_ambience(dur, sample_rate, rng, level_lin=0.015)

    elif scenario_id == "08_overlapping_dialogue_and_effects":
        title = "Overlapping Dialogue & Effects"
        desc = "Normal speech overlapped simultaneously by midrange impacts and crowd/wind noise."
        dlg = _synth_dialogue(dur, sample_rate, rng, level_lin=0.14, active_windows=[(0.4, 5.6)])
        mus = zeros.copy()
        sfx = _synth_ambience(dur, sample_rate, rng, level_lin=0.28) + _synth_gunfire(
            n, sample_rate, rng, [1.3, 2.8, 4.3], peak_lin=0.55
        )

    elif scenario_id == "09_stereo_dialogue_and_panning":
        title = "Stereo Dialogue & Panning"
        desc = "Dialogue panning smoothly from left (-0.72) to right (+0.72) over light stereo score."
        pan_curve = np.linspace(-0.72, 0.72, n)
        dlg = _synth_dialogue(dur, sample_rate, rng, level_lin=0.18, pan=pan_curve, active_windows=[(0.3, 5.7)])
        mus = _synth_music(dur, sample_rate, rng, level_lin=0.16)
        sfx = zeros.copy()

    else:  # 10_sudden_scene_transitions
        title = "Sudden Scene Transitions"
        desc = "Abrupt cut from quiet dialogue (0-2.5s) to loud explosion/music action (2.5-4.3s) back to quiet dialogue (4.3-6.0s)."
        dlg = _synth_dialogue(
            dur, sample_rate, rng, level_lin=0.075, active_windows=[(0.2, 2.4), (4.35, 5.85)]
        )
        mus_full = _synth_music(dur, sample_rate, rng, level_lin=0.38)
        action_gate = np.zeros((n, 1), dtype=np.float64)
        s0, s1 = int(2.5 * sample_rate), int(4.3 * sample_rate)
        action_gate[s0:s1] = 1.0
        mus = mus_full * (0.12 + 0.88 * action_gate)
        sfx = _synth_explosion(n, sample_rate, rng, [2.55], peak_lin=0.92)

    mix_raw = dlg + mus + sfx
    # Keep mix strictly unclipped at input
    peak = float(np.max(np.abs(mix_raw)))
    if peak > 0.96:
        scale = 0.96 / peak
        dlg *= scale
        mus *= scale
        sfx *= scale
        mix_raw *= scale

    return FixtureSpec(
        scenario_id=scenario_id,
        title=title,
        description=desc,
        mix=AudioBuffer(samples=mix_raw, sample_rate=sample_rate, source_channels=2, source_sample_width=2),
        dialogue_stem=dlg,
        music_stem=mus,
        effects_stem=sfx,
    )


def generate_all_fixtures(
    output_dir: str | Path = Path("laboratory/sample_audio"),
    sample_rate: int = 48000,
    save_stems: bool = False,
) -> list[tuple[FixtureSpec, Path]]:
    """Generate and save all 10 required WAV fixtures into output_dir."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    generated: list[tuple[FixtureSpec, Path]] = []

    for scenario_id in SCENARIO_IDS:
        spec = generate_fixture(scenario_id, sample_rate=sample_rate)
        wav_path = out_root / f"{scenario_id}.wav"
        write_wav(wav_path, spec.mix, sample_width=2)
        if save_stems:
            stems_dir = out_root / "stems" / scenario_id
            write_wav(stems_dir / "dialogue.wav", spec.dialogue_stem, sample_rate=sample_rate)
            write_wav(stems_dir / "music.wav", spec.music_stem, sample_rate=sample_rate)
            write_wav(stems_dir / "effects.wav", spec.effects_stem, sample_rate=sample_rate)
        generated.append((spec, wav_path))

    return generated
