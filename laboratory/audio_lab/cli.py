"""Command-line interface for the ClearVoice Offline Audio Laboratory."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .fixtures import SCENARIO_IDS, generate_all_fixtures, generate_fixture
from .listening_evaluation import create_listening_package, summarise_scorecard
from .metrics import analyze_metrics
from .pipeline import ClearVoiceEngine
from .profiles import DEFAULT_MODE_ID, MODE_PROFILES
from .separator import ModelTestRegistry
from .wav_io import inspect_wav, read_wav, write_wav


def run_benchmark_suite(
    mode_id: str = DEFAULT_MODE_ID,
    separator_id: str = "dsp_baseline",
    strength: float = 1.0,
    report_path: str | Path | None = None,
) -> dict[str, object]:
    """Run the 10-scenario synthetic soundtrack suite and return structured results."""
    registry = ModelTestRegistry()
    engine = ClearVoiceEngine(separator=registry.get(separator_id))

    scenarios: list[dict[str, object]] = []
    for scenario_id in SCENARIO_IDS:
        fixture = generate_fixture(scenario_id)
        res = engine.process(fixture.mix, mode_id=mode_id, strength=strength)
        scenarios.append(
            {
                "scenario_id": scenario_id,
                "title": fixture.title,
                "processing_time_sec": round(res.processing_time_sec, 4),
                "realtime_factor": round(res.realtime_factor, 4),
                "input_metrics": asdict(res.input_metrics),
                "output_metrics": asdict(res.output_metrics),
                "mean_dialogue_confidence": round(float(res.separation.metadata.get("mean_dialogue_confidence", 0.0)), 4),
                "peak_transient_risk": round(float(res.separation.metadata.get("peak_transient_risk", 0.0)), 4),
            }
        )

    payload: dict[str, object] = {
        "mode_id": mode_id,
        "separator_id": separator_id,
        "strength": strength,
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }

    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clearvoice-lab", description="ClearVoice Offline Audio Laboratory CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect WAV header and loudness metrics")
    p_insp.add_argument("input_wav", type=Path)

    p_proc = sub.add_parser("process", help="Process a stereo WAV file with ClearVoice DSP")
    p_proc.add_argument("input_wav", type=Path)
    p_proc.add_argument("output_wav", type=Path)
    p_proc.add_argument("--mode", default=DEFAULT_MODE_ID, choices=list(MODE_PROFILES.keys()))
    p_proc.add_argument("--strength", type=float, default=1.0)
    p_proc.add_argument("--separator", default="dsp_baseline")
    p_proc.add_argument("--bypass", action="store_true")

    p_gen = sub.add_parser("generate-fixtures", help="Generate the 10 MIT/CC0 synthetic WAV fixtures")
    p_gen.add_argument("--dir", type=Path, default=Path("laboratory/sample_audio"))
    p_gen.add_argument("--save-stems", action="store_true")

    p_bench = sub.add_parser("benchmark-suite", help="Benchmark the 10-scenario suite and write JSON report")
    p_bench.add_argument("--mode", default=DEFAULT_MODE_ID, choices=list(MODE_PROFILES.keys()))
    p_bench.add_argument("--separator", default="dsp_baseline")
    p_bench.add_argument("--strength", type=float, default=1.0)
    p_bench.add_argument(
        "--out",
        type=Path,
        default=Path("laboratory/evaluation_reports/baseline_suite_report.json"),
    )

    p_listen = sub.add_parser("create-listening-package", help="Render blind A/B/C WAVs and a real-audio scorecard")
    p_listen.add_argument("manifest", type=Path, help="JSON manifest of licensed real WAV clips")
    p_listen.add_argument("--out", type=Path, default=Path("laboratory/evaluation_reports/real_audio_run"))
    p_listen.add_argument("--modes", nargs="+", default=["smart_balance", "dialogue_boost"], choices=list(MODE_PROFILES.keys()))
    p_listen.add_argument("--separator", default="dsp_baseline")
    p_listen.add_argument("--strength", type=float, default=1.0)
    p_listen.add_argument("--seed", type=int, default=20261202)

    p_summary = sub.add_parser("summarise-listening", help="Reveal completed blind ratings and summarise listener votes")
    p_summary.add_argument("scorecard", type=Path)
    p_summary.add_argument("reveal_key", type=Path)
    p_summary.add_argument("--out", type=Path, default=Path("laboratory/evaluation_reports/real_audio_run/listener_summary.json"))

    args = parser.parse_args(argv)

    if args.command == "inspect":
        meta = inspect_wav(args.input_wav)
        audio = read_wav(args.input_wav)
        metrics = analyze_metrics(audio)
        print(json.dumps({"metadata": asdict(meta) | {"path": str(meta.path)}, "metrics": asdict(metrics)}, indent=2))
        return 0

    if args.command == "process":
        registry = ModelTestRegistry()
        engine = ClearVoiceEngine(separator=registry.get(args.separator))
        audio = read_wav(args.input_wav)
        res = engine.process(audio, mode_id=args.mode, strength=args.strength, bypass=args.bypass)
        write_wav(args.output_wav, res.output_audio, sample_width=max(2, min(3, audio.source_sample_width)))
        summary = {
            "output_wav": str(args.output_wav),
            "mode_id": res.mode_id,
            "separator_id": res.separator_id,
            "processing_time_sec": round(res.processing_time_sec, 4),
            "realtime_factor": round(res.realtime_factor, 4),
            "input_lufs": round(res.input_metrics.integrated_lufs, 2),
            "output_lufs": round(res.output_metrics.integrated_lufs, 2),
            "input_true_peak_dbtp": round(res.input_metrics.true_peak_dbtp, 2),
            "output_true_peak_dbtp": round(res.output_metrics.true_peak_dbtp, 2),
            "input_lra_lu": round(res.input_metrics.loudness_range_lu, 2),
            "output_lra_lu": round(res.output_metrics.loudness_range_lu, 2),
            "clipped_samples": res.output_metrics.clipped_samples,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "generate-fixtures":
        generated = generate_all_fixtures(output_dir=args.dir, save_stems=args.save_stems)
        for spec, path in generated:
            print(f"{spec.scenario_id}: {path}")
        return 0

    if args.command == "benchmark-suite":
        payload = run_benchmark_suite(
            mode_id=args.mode,
            separator_id=args.separator,
            strength=args.strength,
            report_path=args.out,
        )
        print(f"Benchmarked {payload['scenario_count']} scenarios -> {args.out}")
        for row in payload["scenarios"]:  # type: ignore[attr-defined]
            inp = row["input_metrics"]
            out = row["output_metrics"]
            print(
                f"  {row['scenario_id']:40s} | "
                f"LUFS {inp['integrated_lufs']:6.1f} -> {out['integrated_lufs']:6.1f} | "
                f"TP {inp['true_peak_dbtp']:5.1f} -> {out['true_peak_dbtp']:5.1f} dBTP | "
                f"LRA {inp['loudness_range_lu']:4.1f} -> {out['loudness_range_lu']:4.1f} LU | "
                f"RTF {row['realtime_factor']:.3f}"
            )
        return 0

    if args.command == "create-listening-package":
        payload = create_listening_package(args.manifest, args.out, tuple(args.modes), args.separator, args.strength, args.seed)
        print(f"Created blind listening package for {payload['clip_count']} clip(s) -> {payload['output_dir']}")
        return 0

    if args.command == "summarise-listening":
        payload = summarise_scorecard(args.scorecard, args.reveal_key, args.out)
        print(json.dumps(payload, indent=2))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
