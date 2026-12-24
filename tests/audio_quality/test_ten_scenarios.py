"""Audio quality verification across all 10 required movie soundtrack scenarios."""

import numpy as np

from laboratory.audio_lab.fixtures import SCENARIO_IDS, generate_fixture
from laboratory.audio_lab.pipeline import ClearVoiceEngine


def test_all_ten_scenarios_no_clipping_no_silence_and_realtime_headroom() -> None:
    engine = ClearVoiceEngine()

    for scenario_id in SCENARIO_IDS:
        fixture = generate_fixture(scenario_id)
        res = engine.process(fixture.mix, mode_id="smart_balance", strength=1.0)

        assert res.output_metrics.clipped_samples == 0, f"{scenario_id} clipped"
        assert res.output_metrics.true_peak_dbtp <= -0.95, f"{scenario_id} exceeded true-peak ceiling"
        assert res.output_metrics.integrated_lufs > -45.0, f"{scenario_id} unexpectedly silent"
        assert res.realtime_factor < 1.0, f"{scenario_id} slower than real-time on CPU ({res.realtime_factor:.2f})"


def test_explosion_control_and_night_compression() -> None:
    engine = ClearVoiceEngine()
    fx_expl = generate_fixture("04_sudden_loud_explosions_no_dialogue")
    res_night = engine.process(fx_expl.mix, mode_id="night", strength=1.0)

    # Night mode must clamp extreme explosions well below -1.4 dBTP while lifting quiet bed
    assert res_night.output_metrics.true_peak_dbtp <= -1.4
    assert res_night.output_metrics.loudness_range_lu <= fx_expl.mix.duration_sec * 3.0


def test_non_dialogue_scenes_stay_natural_and_low_dialogue_confidence() -> None:
    engine = ClearVoiceEngine()
    music_fx = generate_fixture("05_music_only_scene")
    res = engine.process(music_fx.mix, mode_id="smart_balance")
    # Music-only scene should not mistakenly claim 80%+ dialogue activity
    assert res.output_metrics.dialogue_activity_pct < 45.0
    # Stereo character preserved (not collapsed to mono == 1.0)
    assert res.output_metrics.stereo_correlation < 0.99


def test_stereo_dialogue_panning_preserved() -> None:
    engine = ClearVoiceEngine()
    pan_fx = generate_fixture("09_stereo_dialogue_and_panning")
    res = engine.process(pan_fx.mix, mode_id="cinema")

    out = res.output_audio.samples
    n = out.shape[0]
    first_quarter = out[: n // 4]
    last_quarter = out[(3 * n) // 4 :]

    # Panning moves from left (-0.72) in first quarter to right (+0.72) in last quarter
    assert np.sum(first_quarter[:, 0] ** 2) > np.sum(first_quarter[:, 1] ** 2)
    assert np.sum(last_quarter[:, 1] ** 2) > np.sum(last_quarter[:, 0] ** 2)
