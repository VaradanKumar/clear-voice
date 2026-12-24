"""Blind listening-package creation and scorecard summarisation for real WAV clips."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import re
from typing import Any

from .pipeline import ClearVoiceEngine
from .profiles import MODE_PROFILES
from .separator import ModelTestRegistry
from .wav_io import read_wav, write_wav


_LABELS = ("A", "B", "C", "D", "E", "F")
_NO_DIFFERENCE = "NONE"


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    if not name:
        raise ValueError("Clip id must contain at least one letter or number")
    return name


def _load_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path).resolve()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = raw["clips"] if isinstance(raw, dict) else raw
    if not isinstance(clips, list) or not clips:
        raise ValueError("Manifest must contain a non-empty 'clips' list")

    seen: set[str] = set()
    prepared: list[dict[str, Any]] = []
    for item in clips:
        if not isinstance(item, dict):
            raise ValueError("Each manifest clip must be an object")
        clip_id = _safe_name(str(item.get("id", "")))
        if clip_id in seen:
            raise ValueError(f"Duplicate clip id: {clip_id}")
        seen.add(clip_id)
        wav_value = item.get("wav")
        if not isinstance(wav_value, str) or not wav_value:
            raise ValueError(f"Clip '{clip_id}' needs a WAV path in 'wav'")
        wav_path = (manifest_path.parent / wav_value).resolve()
        if not wav_path.is_file():
            raise FileNotFoundError(f"WAV for clip '{clip_id}' was not found: {wav_path}")
        prepared.append({**item, "id": clip_id, "wav_path": wav_path})
    return prepared


def _write_scorecard(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "listener_id", "clip_id", "category", "versions", "preferred_version",
        "intelligibility_version", "naturalness_version", "artifact_severity_0_to_3",
        "artifacts_heard", "comments",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_listening_package(
    manifest_path: str | Path,
    output_dir: str | Path,
    modes: tuple[str, ...] = ("smart_balance", "dialogue_boost"),
    separator_id: str = "dsp_baseline",
    strength: float = 1.0,
    seed: int = 20261202,
) -> dict[str, object]:
    """Render blind A/B/C WAVs, objective telemetry, and a listener scorecard.

    The reveal key is intentionally written separately so listeners can rate versions
    without seeing which one is bypass or a particular ClearVoice mode.
    """
    if not modes:
        raise ValueError("Choose at least one ClearVoice mode")
    unknown = [mode for mode in modes if mode not in MODE_PROFILES]
    if unknown:
        raise ValueError(f"Unknown listening mode(s): {', '.join(unknown)}")
    if len(modes) + 1 > len(_LABELS):
        raise ValueError(f"At most {len(_LABELS) - 1} processing modes are supported")

    clips = _load_manifest(manifest_path)
    out = Path(output_dir)
    audio_dir = out / "audio"
    out.mkdir(parents=True, exist_ok=True)
    registry = ModelTestRegistry()
    engine = ClearVoiceEngine(separator=registry.get(separator_id))
    rng = random.Random(seed)
    score_rows: list[dict[str, str]] = []
    report_clips: list[dict[str, object]] = []
    reveal_clips: list[dict[str, object]] = []

    for clip in clips:
        audio = read_wav(clip["wav_path"])
        candidates: list[tuple[str, object]] = [("bypass", engine.process(audio, bypass=True))]
        candidates.extend((mode, engine.process(audio, mode_id=mode, strength=strength)) for mode in modes)
        rng.shuffle(candidates)
        labels = _LABELS[: len(candidates)]
        clip_dir = audio_dir / clip["id"]
        label_to_variant: dict[str, str] = {}
        telemetry: dict[str, object] = {}

        for label, (variant, result) in zip(labels, candidates, strict=True):
            write_wav(clip_dir / f"{label}.wav", result.output_audio, sample_width=max(2, min(3, audio.source_sample_width)))
            label_to_variant[label] = variant
            telemetry[label] = {
                "integrated_lufs": round(result.output_metrics.integrated_lufs, 2),
                "true_peak_dbtp": round(result.output_metrics.true_peak_dbtp, 2),
                "loudness_range_lu": round(result.output_metrics.loudness_range_lu, 2),
                "stereo_correlation": round(result.output_metrics.stereo_correlation, 4),
                "clipped_samples": result.output_metrics.clipped_samples,
                "processing_time_sec": round(result.processing_time_sec, 4),
                "realtime_factor": round(result.realtime_factor, 4),
            }

        category = str(clip.get("category", "unclassified"))
        score_rows.append({
            "listener_id": "", "clip_id": clip["id"], "category": category,
            "versions": "/".join(labels), "preferred_version": "", "intelligibility_version": "",
            "naturalness_version": "", "artifact_severity_0_to_3": "", "artifacts_heard": "", "comments": "",
        })
        report_clips.append({
            "id": clip["id"], "title": clip.get("title", clip["id"]), "category": category,
            "source_url": clip.get("source_url", ""), "license": clip.get("license", ""),
            "duration_sec": round(audio.duration_sec, 3), "versions": list(labels), "objective_metrics": telemetry,
        })
        reveal_clips.append({"id": clip["id"], "label_to_variant": label_to_variant})

    _write_scorecard(out / "listening_scorecard.csv", score_rows)
    (out / "comparison_report.json").write_text(json.dumps({
        "purpose": "Objective telemetry only; it does not prove dialogue intelligibility.",
        "separator_id": separator_id, "strength": strength, "clips": report_clips,
    }, indent=2), encoding="utf-8")
    (out / "REVEAL_AFTER_LISTENING.json").write_text(json.dumps({"clips": reveal_clips}, indent=2), encoding="utf-8")
    (out / "README.txt").write_text(
        "Listen to each clip's A.wav/B.wav/C.wav at matched playback volume; replay them back-to-back if needed.\n"
        "Complete listening_scorecard.csv before opening REVEAL_AFTER_LISTENING.json.\n"
        "For preference, intelligibility, or naturalness, enter A/B/C or NONE if you hear no clear difference.\n"
        "Artifact severity is 0 (none) to 3 (severe); describe any artifacts in the scorecard.\n",
        encoding="utf-8",
    )
    return {"clip_count": len(clips), "output_dir": str(out), "versions_per_clip": len(modes) + 1}


def summarise_scorecard(scorecard_path: str | Path, reveal_path: str | Path, output_path: str | Path) -> dict[str, object]:
    """Reveal blind labels and produce a compact preference summary after listening."""
    with Path(scorecard_path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    reveal = json.loads(Path(reveal_path).read_text(encoding="utf-8"))
    mappings = {item["id"]: item["label_to_variant"] for item in reveal["clips"]}
    totals: dict[str, dict[str, int]] = {}
    no_difference = {"preferred": 0, "intelligibility": 0, "naturalness": 0}
    artifact_total = 0.0
    artifact_count = 0
    completed = 0
    for row in rows:
        mapping = mappings.get(row.get("clip_id", ""), {})
        selected = row.get("preferred_version", "").strip().upper()
        if selected == _NO_DIFFERENCE:
            no_difference["preferred"] += 1
            completed += 1
        elif selected in mapping:
            variant = mapping[selected]
            totals.setdefault(variant, {"preferred": 0, "intelligibility": 0, "naturalness": 0})["preferred"] += 1
            completed += 1
        for field, key in (("intelligibility_version", "intelligibility"), ("naturalness_version", "naturalness")):
            choice = row.get(field, "").strip().upper()
            if choice == _NO_DIFFERENCE:
                no_difference[key] += 1
            elif choice in mapping:
                variant = mapping[choice]
                totals.setdefault(variant, {"preferred": 0, "intelligibility": 0, "naturalness": 0})[key] += 1
        try:
            severity = float(row.get("artifact_severity_0_to_3", ""))
            if 0 <= severity <= 3:
                artifact_total += severity
                artifact_count += 1
        except ValueError:
            pass
    payload: dict[str, object] = {
        "completed_preference_ratings": completed,
        "variant_votes": totals,
        "no_difference_ratings": no_difference,
        "mean_artifact_severity_0_to_3": round(artifact_total / artifact_count, 2) if artifact_count else None,
        "artifact_ratings_count": artifact_count,
    }
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
