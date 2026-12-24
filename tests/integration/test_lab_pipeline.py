"""Integration tests for the offline WAV processing workflow and CLI."""

from pathlib import Path
import numpy as np

from laboratory.audio_lab.cli import main as cli_main
from laboratory.audio_lab.listening_evaluation import create_listening_package, summarise_scorecard
from laboratory.audio_lab.fixtures import generate_fixture
from laboratory.audio_lab.pipeline import ClearVoiceEngine
from laboratory.audio_lab.profiles import MODE_PROFILES
from laboratory.audio_lab.wav_io import read_wav, write_wav


def test_end_to_end_wav_processing_across_all_modes(tmp_path: Path) -> None:
    fixture = generate_fixture("01_quiet_dialogue_under_music")
    in_wav = tmp_path / "input.wav"
    write_wav(in_wav, fixture.mix)

    loaded = read_wav(in_wav)
    engine = ClearVoiceEngine()

    for mode_id in MODE_PROFILES:
        res = engine.process(loaded, mode_id=mode_id, strength=1.0)
        out_wav = tmp_path / f"out_{mode_id}.wav"
        write_wav(out_wav, res.output_audio)
        reloaded = read_wav(out_wav)
        assert reloaded.num_frames == loaded.num_frames
        assert res.output_metrics.clipped_samples == 0
        assert res.output_metrics.true_peak_dbtp <= -0.95


def test_bypass_preserves_original_audio() -> None:
    fixture = generate_fixture("03_dialogue_under_explosions_and_gunfire")
    engine = ClearVoiceEngine()
    res = engine.process(fixture.mix, mode_id="dialogue_boost", bypass=True)
    assert np.allclose(res.output_audio.samples, fixture.mix.samples, atol=1e-12)


def test_cli_process_and_inspect(tmp_path: Path, capsys) -> None:
    fixture = generate_fixture("02_quiet_dialogue_under_action_effects")
    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    write_wav(in_wav, fixture.mix)

    assert cli_main(["inspect", str(in_wav)]) == 0
    capsys.readouterr()

    assert cli_main(["process", str(in_wav), str(out_wav), "--mode", "smart_balance"]) == 0
    assert out_wav.exists()


def test_real_audio_listening_package_and_summary(tmp_path: Path) -> None:
    fixture = generate_fixture("07_quiet_scene")
    clip = tmp_path / "clip.wav"
    write_wav(clip, fixture.mix)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"clips": [{"id": "quiet", "wav": "clip.wav", "category": "quiet"}]}', encoding="utf-8")

    package = tmp_path / "package"
    result = create_listening_package(manifest, package, modes=("cinema",), seed=7)
    assert result["versions_per_clip"] == 2
    assert (package / "audio" / "quiet" / "A.wav").exists()
    assert (package / "audio" / "quiet" / "B.wav").exists()
    scorecard = package / "listening_scorecard.csv"
    rows = scorecard.read_text(encoding="utf-8").splitlines()
    scorecard.write_text(rows[0] + "\nlistener,quiet,quiet,A/B,A,A,B,1,none,clear\n", encoding="utf-8")
    summary = summarise_scorecard(scorecard, package / "REVEAL_AFTER_LISTENING.json", package / "summary.json")
    assert summary["completed_preference_ratings"] == 1
    assert (package / "summary.json").exists()


def test_listening_summary_accepts_no_clear_difference(tmp_path: Path) -> None:
    fixture = generate_fixture("07_quiet_scene")
    clip = tmp_path / "clip.wav"
    write_wav(clip, fixture.mix)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"clips": [{"id": "quiet", "wav": "clip.wav"}]}', encoding="utf-8")

    package = tmp_path / "package"
    create_listening_package(manifest, package, modes=("cinema",), seed=7)
    scorecard = package / "listening_scorecard.csv"
    rows = scorecard.read_text(encoding="utf-8").splitlines()
    scorecard.write_text(
        rows[0] + "\nlistener,quiet,unclassified,A/B,NONE,NONE,NONE,0,,,No clear audible difference\n",
        encoding="utf-8",
    )

    summary = summarise_scorecard(
        scorecard, package / "REVEAL_AFTER_LISTENING.json", package / "summary.json"
    )

    assert summary["completed_preference_ratings"] == 1
    assert summary["no_difference_ratings"] == {
        "preferred": 1, "intelligibility": 1, "naturalness": 1
    }
