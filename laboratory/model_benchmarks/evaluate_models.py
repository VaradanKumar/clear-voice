"""Milestone 2 Model Evaluation Harness across all 10 scenarios and Section 8 metrics."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import tracemalloc
import numpy as np
import psutil

from laboratory.audio_lab.fixtures import SCENARIO_IDS, generate_fixture
from laboratory.audio_lab.pipeline import ClearVoiceEngine
from laboratory.audio_lab.separator import ModelTestRegistry


_EPS = 1e-12


def _si_sdr_db(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (dB) on stereo flattened signals."""
    est = estimate.reshape(-1)
    ref = reference.reshape(-1)
    ref_energy = float(np.dot(ref, ref))
    if ref_energy < 1e-10:
        return 0.0
    alpha = float(np.dot(est, ref)) / (ref_energy + _EPS)
    target = alpha * ref
    noise = est - target
    return float(10.0 * np.log10((np.dot(target, target) + _EPS) / (np.dot(noise, noise) + _EPS)))


def _leakage_ratio_db(est_dialogue: np.ndarray, interfering_stem: np.ndarray) -> float:
    """Measure projected energy of an interfering stem (music or SFX) inside est_dialogue."""
    est = est_dialogue.reshape(-1)
    intf = interfering_stem.reshape(-1)
    intf_e = float(np.dot(intf, intf))
    est_e = float(np.dot(est, est))
    if intf_e < 1e-10 or est_e < 1e-10:
        return -60.0
    proj = (float(np.dot(est, intf)) ** 2) / (intf_e + _EPS)
    return float(10.0 * np.log10(max(proj, 1e-12) / (est_e + _EPS)))


def _stereo_pan_error(est_dialogue: np.ndarray, true_dialogue: np.ndarray) -> float:
    """Measure absolute L/R energy balance difference between estimated and true dialogue."""
    if float(np.sum(true_dialogue**2)) < 1e-10:
        return 0.0
    true_lr = float(np.sum(true_dialogue[:, 0] ** 2) / (np.sum(true_dialogue**2) + _EPS))
    est_lr = float(np.sum(est_dialogue[:, 0] ** 2) / (np.sum(est_dialogue**2) + _EPS))
    return abs(est_lr - true_lr)


def benchmark_separator(separator_id: str, registry: ModelTestRegistry) -> dict[str, object]:
    """Benchmark one separator across all 10 scenarios with CPU/RAM/latency/quality telemetry."""
    separator = registry.get(separator_id)
    engine = ClearVoiceEngine(separator=separator)
    proc = psutil.Process(os.getpid())

    per_scenario: list[dict[str, object]] = []
    tracemalloc.start()
    rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    for scenario_id in SCENARIO_IDS:
        fx = generate_fixture(scenario_id)

        cpu_t0 = proc.cpu_times()
        wall_t0 = time.perf_counter()
        sep_res = separator.separate(fx.mix)
        sep_wall = time.perf_counter() - wall_t0
        cpu_t1 = proc.cpu_times()

        pipe_res = engine.process(fx.mix, mode_id="smart_balance", strength=1.0)
        cpu_used = (cpu_t1.user - cpu_t0.user) + (cpu_t1.system - cpu_t0.system)
        cpu_pct_single_core = (cpu_used / max(1e-6, sep_wall)) * 100.0

        has_dlg = float(np.sum(fx.dialogue_stem**2)) > 1e-8
        si_sdr = _si_sdr_db(sep_res.dialogue, fx.dialogue_stem) if has_dlg else None
        mus_leak = _leakage_ratio_db(sep_res.dialogue, fx.music_stem) if float(np.sum(fx.music_stem**2)) > 1e-8 else None
        sfx_leak = _leakage_ratio_db(sep_res.dialogue, fx.effects_stem) if float(np.sum(fx.effects_stem**2)) > 1e-8 else None
        pan_err = _stereo_pan_error(sep_res.dialogue, fx.dialogue_stem) if has_dlg else 0.0

        # Non-dialogue preservation check: on no-dialogue clips, false speech confidence should be low
        mean_conf = float(np.mean(sep_res.dialogue_confidence))

        per_scenario.append(
            {
                "scenario_id": scenario_id,
                "has_dialogue": has_dlg,
                "sep_time_ms": round(sep_wall * 1000.0, 2),
                "sep_rtf": round(sep_wall / fx.mix.duration_sec, 4),
                "full_pipeline_rtf": round(pipe_res.realtime_factor, 4),
                "cpu_pct_1core": round(cpu_pct_single_core, 1),
                "si_sdr_db": round(si_sdr, 2) if si_sdr is not None else None,
                "music_leakage_db": round(mus_leak, 2) if mus_leak is not None else None,
                "effects_leakage_db": round(sfx_leak, 2) if sfx_leak is not None else None,
                "stereo_pan_error": round(pan_err, 4),
                "mean_dialogue_confidence": round(mean_conf, 4),
                "output_true_peak_dbtp": round(pipe_res.output_metrics.true_peak_dbtp, 2),
                "output_lufs": round(pipe_res.output_metrics.integrated_lufs, 2),
            }
        )

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    dlg_rows = [r for r in per_scenario if r["has_dialogue"]]
    nodlg_rows = [r for r in per_scenario if not r["has_dialogue"]]
    mus_rows = [r for r in per_scenario if r["music_leakage_db"] is not None]
    sfx_rows = [r for r in per_scenario if r["effects_leakage_db"] is not None]

    lookahead_ms = float(getattr(separator, "lookahead_ms", 21.3))
    summary = {
        "separator_id": separator_id,
        "display_name": getattr(separator, "display_name", separator_id),
        "lookahead_ms": lookahead_ms,
        "mean_sep_rtf": round(float(np.mean([r["sep_rtf"] for r in per_scenario])), 4),
        "mean_full_pipeline_rtf": round(float(np.mean([r["full_pipeline_rtf"] for r in per_scenario])), 4),
        "mean_cpu_pct_1core": round(float(np.mean([r["cpu_pct_1core"] for r in per_scenario])), 1),
        "peak_traced_py_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 2),
        "process_rss_after_mb": round(rss_after_mb, 2),
        "process_rss_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 2),
        "mean_dialogue_si_sdr_db": round(float(np.mean([r["si_sdr_db"] for r in dlg_rows])), 2),
        "mean_music_leakage_db": round(float(np.mean([r["music_leakage_db"] for r in mus_rows])), 2),
        "mean_effects_leakage_db": round(float(np.mean([r["effects_leakage_db"] for r in sfx_rows])), 2),
        "mean_stereo_pan_error": round(float(np.mean([r["stereo_pan_error"] for r in dlg_rows])), 4),
        "mean_conf_with_dialogue": round(float(np.mean([r["mean_dialogue_confidence"] for r in dlg_rows])), 4),
        "mean_conf_no_dialogue": round(float(np.mean([r["mean_dialogue_confidence"] for r in nodlg_rows])), 4),
        "scenarios": per_scenario,
    }
    return summary


def main() -> int:
    registry = ModelTestRegistry(include_optional=True)
    model_ids = registry.list_ids()
    print(f"Evaluating registered models: {model_ids}")

    results = [benchmark_separator(mid, registry) for mid in model_ids]
    out_path = Path("laboratory/evaluation_reports/model_evaluation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"models": results}, indent=2), encoding="utf-8")

    print(f"\nSaved full evaluation report -> {out_path}\n")
    header = (
        f"{'Model':18s} | {'Sep RTF':7s} | {'Full RTF':8s} | {'Latency':8s} | "
        f"{'SI-SDR':7s} | {'MusLeak':8s} | {'SfxLeak':8s} | {'Conf(D/NoD)':11s} | {'PanErr':6s} | {'RSS MB':7s}"
    )
    print(header)
    print("-" * len(header))
    for m in results:
        print(
            f"{m['separator_id']:18s} | "
            f"{m['mean_sep_rtf']:7.3f} | "
            f"{m['mean_full_pipeline_rtf']:8.3f} | "
            f"{m['lookahead_ms']:6.1f}ms | "
            f"{m['mean_dialogue_si_sdr_db']:5.2f}dB | "
            f"{m['mean_music_leakage_db']:6.2f}dB | "
            f"{m['mean_effects_leakage_db']:6.2f}dB | "
            f"{m['mean_conf_with_dialogue']:.2f} / {m['mean_conf_no_dialogue']:.2f} | "
            f"{m['mean_stereo_pan_error']:6.4f} | "
            f"{m['process_rss_after_mb']:7.1f}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
