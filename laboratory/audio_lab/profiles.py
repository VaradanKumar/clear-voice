"""Listening mode parameter profiles sharing a single ClearVoice audio engine."""

from __future__ import annotations

from .types import ModeProfile


MODE_PROFILES: dict[str, ModeProfile] = {
    "smart_balance": ModeProfile(
        mode_id="smart_balance",
        display_name="Smart Balance",
        description=(
            "Default mode. Lifts quiet dialogue, gently attenuates competing music and effects "
            "during speech, tames sudden loud scenes, and preserves natural soundtrack balance."
        ),
        dialogue_highpass_hz=85.0,
        dialogue_presence_db=2.8,
        dialogue_presence_hz=3000.0,
        dialogue_upward_threshold_db=-26.0,
        dialogue_upward_ratio=2.0,
        dialogue_upward_max_boost_db=6.5,
        dialogue_makeup_db=1.8,
        dialogue_duck_sensitivity=0.85,
        music_duck_max_db=5.5,
        effects_duck_max_db=6.5,
        duck_attack_ms=18.0,
        duck_hold_ms=180.0,
        duck_release_ms=420.0,
        dry_safety_blend=0.22,
        comp_threshold_db=-20.0,
        comp_ratio=2.8,
        comp_knee_db=6.0,
        comp_attack_ms=12.0,
        comp_release_ms=220.0,
        target_lufs=-16.0,
        max_makeup_gain_db=9.0,
        limiter_ceiling_dbtp=-1.0,
        limiter_lookahead_ms=5.0,
        limiter_release_ms=90.0,
    ),
    "dialogue_boost": ModeProfile(
        mode_id="dialogue_boost",
        display_name="Dialogue Boost",
        description=(
            "Strongly prioritises speech clarity and reduces competing music, explosions, and "
            "environmental noise during speech without removing non-dialogue scenes."
        ),
        dialogue_highpass_hz=95.0,
        dialogue_presence_db=4.2,
        dialogue_presence_hz=3100.0,
        dialogue_upward_threshold_db=-24.0,
        dialogue_upward_ratio=2.4,
        dialogue_upward_max_boost_db=8.5,
        dialogue_makeup_db=3.2,
        dialogue_duck_sensitivity=1.0,
        music_duck_max_db=8.5,
        effects_duck_max_db=9.5,
        duck_attack_ms=14.0,
        duck_hold_ms=220.0,
        duck_release_ms=460.0,
        dry_safety_blend=0.16,
        comp_threshold_db=-19.0,
        comp_ratio=3.2,
        comp_knee_db=6.0,
        comp_attack_ms=10.0,
        comp_release_ms=200.0,
        target_lufs=-15.5,
        max_makeup_gain_db=10.5,
        limiter_ceiling_dbtp=-1.0,
        limiter_lookahead_ms=5.0,
        limiter_release_ms=85.0,
    ),
    "cinema": ModeProfile(
        mode_id="cinema",
        display_name="Cinema",
        description=(
            "Preserves original stereo imaging and theatrical dynamics while adding subtle "
            "dialogue clarity and gentle peak protection."
        ),
        dialogue_highpass_hz=75.0,
        dialogue_presence_db=1.6,
        dialogue_presence_hz=2900.0,
        dialogue_upward_threshold_db=-30.0,
        dialogue_upward_ratio=1.5,
        dialogue_upward_max_boost_db=3.5,
        dialogue_makeup_db=0.8,
        dialogue_duck_sensitivity=0.45,
        music_duck_max_db=2.5,
        effects_duck_max_db=3.0,
        duck_attack_ms=25.0,
        duck_hold_ms=160.0,
        duck_release_ms=500.0,
        dry_safety_blend=0.40,
        comp_threshold_db=-14.0,
        comp_ratio=2.0,
        comp_knee_db=8.0,
        comp_attack_ms=18.0,
        comp_release_ms=280.0,
        target_lufs=-18.0,
        max_makeup_gain_db=5.5,
        limiter_ceiling_dbtp=-1.0,
        limiter_lookahead_ms=6.0,
        limiter_release_ms=110.0,
    ),
    "night": ModeProfile(
        mode_id="night",
        display_name="Night",
        description=(
            "Strong dynamic-range compression and peak limiting for low-volume listening so "
            "explosions and gunshots stay quiet while whispers remain clear."
        ),
        dialogue_highpass_hz=90.0,
        dialogue_presence_db=3.0,
        dialogue_presence_hz=3000.0,
        dialogue_upward_threshold_db=-25.0,
        dialogue_upward_ratio=2.5,
        dialogue_upward_max_boost_db=9.0,
        dialogue_makeup_db=2.5,
        dialogue_duck_sensitivity=0.75,
        music_duck_max_db=5.0,
        effects_duck_max_db=7.5,
        duck_attack_ms=12.0,
        duck_hold_ms=200.0,
        duck_release_ms=420.0,
        dry_safety_blend=0.22,
        comp_threshold_db=-26.0,
        comp_ratio=4.8,
        comp_knee_db=8.0,
        comp_attack_ms=8.0,
        comp_release_ms=180.0,
        target_lufs=-14.5,
        max_makeup_gain_db=11.0,
        limiter_ceiling_dbtp=-1.5,
        limiter_lookahead_ms=6.0,
        limiter_release_ms=80.0,
    ),
    "volume_leveler": ModeProfile(
        mode_id="volume_leveler",
        display_name="Volume Leveler",
        description=(
            "Maintains consistent overall loudness across quiet and loud scenes with smooth "
            "dynamic-range control and minimal dialogue-dependent ducking."
        ),
        dialogue_highpass_hz=80.0,
        dialogue_presence_db=1.2,
        dialogue_presence_hz=2800.0,
        dialogue_upward_threshold_db=-28.0,
        dialogue_upward_ratio=1.8,
        dialogue_upward_max_boost_db=4.5,
        dialogue_makeup_db=1.0,
        dialogue_duck_sensitivity=0.20,
        music_duck_max_db=1.5,
        effects_duck_max_db=2.0,
        duck_attack_ms=25.0,
        duck_hold_ms=140.0,
        duck_release_ms=480.0,
        dry_safety_blend=0.45,
        comp_threshold_db=-24.0,
        comp_ratio=3.8,
        comp_knee_db=8.0,
        comp_attack_ms=10.0,
        comp_release_ms=240.0,
        target_lufs=-15.5,
        max_makeup_gain_db=10.0,
        limiter_ceiling_dbtp=-1.0,
        limiter_lookahead_ms=5.0,
        limiter_release_ms=95.0,
    ),
}

DEFAULT_MODE_ID = "smart_balance"


def get_mode_profile(mode_id: str) -> ModeProfile:
    """Return a validated listening mode profile by identifier."""
    if mode_id not in MODE_PROFILES:
        valid = ", ".join(MODE_PROFILES.keys())
        raise ValueError(f"Unknown mode '{mode_id}'. Available modes: {valid}")
    return MODE_PROFILES[mode_id]


def list_mode_profiles() -> list[ModeProfile]:
    """Return all listening mode profiles in canonical UI order."""
    return list(MODE_PROFILES.values())
