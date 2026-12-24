"""Tkinter desktop GUI for the ClearVoice Offline Audio Laboratory (Milestone 1)."""

from __future__ import annotations

from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np

from .cli import run_benchmark_suite
from .fixtures import SCENARIO_IDS, generate_all_fixtures
from .metrics import analyze_metrics
from .pipeline import ClearVoiceEngine
from .playback import ABPlayer
from .profiles import DEFAULT_MODE_ID, MODE_PROFILES, list_mode_profiles
from .separator import ModelTestRegistry
from .types import AudioBuffer, AudioMetrics, ProcessingResult
from .wav_io import read_wav, write_wav


class ClearVoiceLabApp:
    """Offline WAV Audio Laboratory for A/B listening and DSP/model verification."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ClearVoice — Offline Audio Laboratory (Milestone 1)")
        self.root.geometry("1080x740")
        self.root.minsize(940, 660)

        self.registry = ModelTestRegistry()
        self.player = ABPlayer()
        self.current_path: Path | None = None
        self.original_audio: AudioBuffer | None = None
        self.original_metrics: AudioMetrics | None = None
        self.last_result: ProcessingResult | None = None
        self._worker_busy = False

        self.mode_var = tk.StringVar(value=DEFAULT_MODE_ID)
        self.separator_var = tk.StringVar(value="dsp_baseline")
        self.strength_var = tk.DoubleVar(value=1.0)
        self.bypass_var = tk.BooleanVar(value=False)
        self.fixture_var = tk.StringVar(value=SCENARIO_IDS[0])
        self.status_var = tk.StringVar(value="Load a stereo WAV file or a synthetic test fixture to begin.")
        self.ab_label_var = tk.StringVar(value="Source: Original")

        self._build_ui()
        self._poll_playback()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 6}

        # Top file & fixture bar
        top = ttk.LabelFrame(self.root, text="WAV Source & Fixtures")
        top.pack(fill="x", **pad)

        ttk.Button(top, text="Import WAV...", command=self._import_wav).pack(side="left", padx=6, pady=6)
        ttk.Label(top, text="Fixture:").pack(side="left", padx=(10, 4))
        ttk.Combobox(
            top,
            textvariable=self.fixture_var,
            values=list(SCENARIO_IDS),
            state="readonly",
            width=36,
        ).pack(side="left", padx=4)
        ttk.Button(top, text="Load Fixture", command=self._load_fixture).pack(side="left", padx=4)
        ttk.Button(top, text="Export Enhanced WAV...", command=self._export_wav).pack(side="right", padx=6)
        ttk.Button(top, text="Run 10-Scenario Suite", command=self._run_suite_async).pack(side="right", padx=4)

        # Processing controls
        ctrl = ttk.LabelFrame(self.root, text="Shared Engine Controls & Model Test Interface")
        ctrl.pack(fill="x", **pad)

        mode_row = ttk.Frame(ctrl)
        mode_row.pack(fill="x", padx=6, pady=4)
        ttk.Label(mode_row, text="Listening Mode:").pack(side="left", padx=(0, 8))
        for prof in list_mode_profiles():
            ttk.Radiobutton(
                mode_row,
                text=prof.display_name,
                value=prof.mode_id,
                variable=self.mode_var,
                command=self._update_mode_desc,
            ).pack(side="left", padx=6)

        self.mode_desc_label = ttk.Label(ctrl, text=MODE_PROFILES[DEFAULT_MODE_ID].description, foreground="#444444")
        self.mode_desc_label.pack(fill="x", padx=8, pady=(0, 4))

        param_row = ttk.Frame(ctrl)
        param_row.pack(fill="x", padx=6, pady=4)

        ttk.Label(param_row, text="Strength:").pack(side="left")
        ttk.Scale(param_row, from_=0.0, to=1.5, variable=self.strength_var, orient="horizontal", length=180).pack(
            side="left", padx=6
        )
        ttk.Checkbutton(param_row, text="Bypass", variable=self.bypass_var).pack(side="left", padx=10)

        ttk.Label(param_row, text="Separator Model:").pack(side="left", padx=(14, 4))
        ttk.Combobox(
            param_row,
            textvariable=self.separator_var,
            values=self.registry.list_ids(),
            state="readonly",
            width=18,
        ).pack(side="left", padx=4)

        self.process_btn = ttk.Button(param_row, text="Process Audio", command=self._process_async)
        self.process_btn.pack(side="right", padx=6)

        # Playback & A/B bar
        play = ttk.LabelFrame(self.root, text="A/B Listening Comparison")
        play.pack(fill="x", **pad)

        ttk.Button(play, text="Play Original", command=lambda: self._play("original")).pack(side="left", padx=6, pady=6)
        ttk.Button(play, text="Play Enhanced", command=lambda: self._play("enhanced")).pack(side="left", padx=4, pady=6)
        ttk.Button(play, text="Live A/B Toggle", command=self._toggle_ab).pack(side="left", padx=8, pady=6)
        ttk.Button(play, text="Stop", command=self.player.stop).pack(side="left", padx=4, pady=6)
        ttk.Label(play, textvariable=self.ab_label_var, font=("Segoe UI", 10, "bold")).pack(side="left", padx=14)
        self.pos_label = ttk.Label(play, text="0.00 s")
        self.pos_label.pack(side="right", padx=10)

        # Waveform / analysis canvas
        viz = ttk.LabelFrame(self.root, text="Waveform Envelope (Gray = Original, Blue = Enhanced, Green = Dialogue Confidence)")
        viz.pack(fill="both", expand=True, **pad)
        self.canvas = tk.Canvas(viz, bg="#14181f", height=180)
        self.canvas.pack(fill="both", expand=True, padx=6, pady=6)

        # Metrics comparison table
        metrics_frame = ttk.LabelFrame(self.root, text="Measurements & Dialogue/Background Analysis")
        metrics_frame.pack(fill="both", expand=False, **pad)

        cols = ("metric", "original", "enhanced")
        self.tree = ttk.Treeview(metrics_frame, columns=cols, show="headings", height=11)
        self.tree.heading("metric", text="Measurement")
        self.tree.heading("original", text="Original")
        self.tree.heading("enhanced", text="Enhanced")
        self.tree.column("metric", width=340)
        self.tree.column("original", width=260)
        self.tree.column("enhanced", width=260)
        self.tree.pack(fill="x", padx=6, pady=6)

        # Status bar
        ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w").pack(
            fill="x", side="bottom"
        )

    def _update_mode_desc(self) -> None:
        self.mode_desc_label.configure(text=MODE_PROFILES[self.mode_var.get()].description)

    def _import_wav(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select Stereo WAV File",
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")],
        )
        if chosen:
            self._load_wav_path(Path(chosen))

    def _load_fixture(self) -> None:
        sample_dir = Path("laboratory/sample_audio")
        target = sample_dir / f"{self.fixture_var.get()}.wav"
        if not target.exists():
            self.status_var.set("Generating synthetic 10-scenario fixtures...")
            self.root.update_idletasks()
            generate_all_fixtures(output_dir=sample_dir)
        self._load_wav_path(target)

    def _load_wav_path(self, path: Path) -> None:
        try:
            self.player.stop()
            audio = read_wav(path)
            metrics = analyze_metrics(audio)
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))
            return

        self.current_path = path
        self.original_audio = audio
        self.original_metrics = metrics
        self.last_result = None
        self.player.set_buffers(audio.samples, None, audio.sample_rate)
        self.ab_label_var.set("Source: Original")
        self._refresh_metrics_table()
        self._draw_waveform()
        self.status_var.set(
            f"Loaded {path.name} | {audio.duration_sec:.2f}s | {audio.sample_rate} Hz | "
            f"{audio.source_channels}ch | Peak {metrics.sample_peak_dbfs:.2f} dBFS"
        )

    def _process_async(self) -> None:
        if self.original_audio is None:
            messagebox.showinfo("No Audio", "Import a WAV file or load a fixture first.")
            return
        if self._worker_busy:
            return

        self._worker_busy = True
        self.process_btn.configure(state="disabled")
        mode_id = self.mode_var.get()
        strength = float(self.strength_var.get())
        bypass = bool(self.bypass_var.get())
        sep_id = self.separator_var.get()
        audio = self.original_audio
        self.status_var.set(f"Processing with {mode_id} ({sep_id})...")

        def _work() -> None:
            try:
                engine = ClearVoiceEngine(separator=self.registry.get(sep_id))
                result = engine.process(audio, mode_id=mode_id, strength=strength, bypass=bypass)
                self.root.after(0, lambda: self._on_process_done(result, None))
            except Exception as exc:  # pragma: no cover
                self.root.after(0, lambda: self._on_process_done(None, exc))

        threading.Thread(target=_work, daemon=True).start()

    def _on_process_done(self, result: ProcessingResult | None, err: Exception | None) -> None:
        self._worker_busy = False
        self.process_btn.configure(state="normal")
        if err is not None or result is None:
            messagebox.showerror("Processing Error", str(err))
            return

        self.last_result = result
        self.player.set_buffers(
            result.input_audio.samples,
            result.output_audio.samples,
            result.output_audio.sample_rate,
        )
        self._refresh_metrics_table()
        self._draw_waveform()
        self.status_var.set(
            f"Processed in {result.processing_time_sec:.3f}s (RTF {result.realtime_factor:.3f}) | "
            f"Mode: {result.mode_id} | Peak {result.output_metrics.true_peak_dbtp:.2f} dBTP | "
            f"LUFS {result.output_metrics.integrated_lufs:.1f}"
        )

    def _run_suite_async(self) -> None:
        if self._worker_busy:
            return
        self._worker_busy = True
        self.status_var.set("Running 10-scenario suite benchmark...")
        mode_id = self.mode_var.get()
        sep_id = self.separator_var.get()
        strength = float(self.strength_var.get())
        report_file = Path("laboratory/evaluation_reports/baseline_suite_report.json")

        def _work() -> None:
            try:
                payload = run_benchmark_suite(
                    mode_id=mode_id,
                    separator_id=sep_id,
                    strength=strength,
                    report_path=report_file,
                )
                self.root.after(0, lambda: self._on_suite_done(payload, report_file, None))
            except Exception as exc:  # pragma: no cover
                self.root.after(0, lambda: self._on_suite_done(None, report_file, exc))

        threading.Thread(target=_work, daemon=True).start()

    def _on_suite_done(self, payload: dict | None, report_file: Path, err: Exception | None) -> None:
        self._worker_busy = False
        if err is not None or payload is None:
            messagebox.showerror("Suite Error", str(err))
            return
        self.status_var.set(f"10-scenario suite complete -> {report_file}")
        messagebox.showinfo(
            "Suite Complete",
            f"Evaluated {payload['scenario_count']} scenarios using {payload['mode_id']}.\nReport saved to:\n{report_file}",
        )

    def _play(self, source: str) -> None:
        try:
            self.player.play(source=source, restart=False)
            self.ab_label_var.set(f"Source: {'Enhanced' if source == 'enhanced' else 'Original'}")
        except Exception as exc:
            messagebox.showwarning("Playback", str(exc))

    def _toggle_ab(self) -> None:
        new_src = self.player.toggle_ab()
        self.ab_label_var.set(f"Source: {'Enhanced' if new_src == 'enhanced' else 'Original'}")

    def _export_wav(self) -> None:
        if self.last_result is None:
            messagebox.showinfo("Nothing to Export", "Process audio first before exporting.")
            return
        default_name = f"{self.current_path.stem}_{self.last_result.mode_id}.wav" if self.current_path else "enhanced.wav"
        chosen = filedialog.asksaveasfilename(
            title="Export Processed WAV",
            initialfile=default_name,
            defaultextension=".wav",
            filetypes=[("WAV audio", "*.wav")],
        )
        if chosen:
            write_wav(chosen, self.last_result.output_audio)
            self.status_var.set(f"Exported processed WAV -> {chosen}")

    def _refresh_metrics_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)

        inp = self.last_result.input_metrics if self.last_result else self.original_metrics
        out = self.last_result.output_metrics if self.last_result else None
        if inp is None:
            return

        def fmt(val: str, has_out: bool = True) -> str:
            return val if (out is not None and has_out) else "-"

        rows = [
            ("Duration / Rate / Channels", f"{inp.duration_sec:.2f}s | {inp.sample_rate} Hz | {inp.channels}ch", fmt(f"{out.duration_sec:.2f}s | {out.sample_rate} Hz | 2ch") if out else "-"),
            ("Sample Peak (dBFS)", f"{inp.sample_peak_dbfs:.2f} dBFS", fmt(f"{out.sample_peak_dbfs:.2f} dBFS") if out else "-"),
            ("True Peak (4x dBTP)", f"{inp.true_peak_dbtp:.2f} dBTP", fmt(f"{out.true_peak_dbtp:.2f} dBTP") if out else "-"),
            ("Integrated Loudness (LUFS)", f"{inp.integrated_lufs:.2f} LUFS", fmt(f"{out.integrated_lufs:.2f} LUFS") if out else "-"),
            ("Loudness Range (LRA)", f"{inp.loudness_range_lu:.2f} LU", fmt(f"{out.loudness_range_lu:.2f} LU") if out else "-"),
            ("RMS Level (dBFS)", f"{inp.rms_dbfs:.2f} dBFS", fmt(f"{out.rms_dbfs:.2f} dBFS") if out else "-"),
            ("Crest Factor (dB)", f"{inp.crest_factor_db:.2f} dB", fmt(f"{out.crest_factor_db:.2f} dB") if out else "-"),
            ("Clipped Samples", f"{inp.clipped_samples}", fmt(f"{out.clipped_samples}") if out else "-"),
            ("Dialogue Activity (%)", f"{inp.dialogue_activity_pct:.1f}%", fmt(f"{out.dialogue_activity_pct:.1f}%") if out else "-"),
            ("Dialogue-to-Background (dB)", f"{inp.dialogue_to_background_db:.2f} dB", fmt(f"{out.dialogue_to_background_db:.2f} dB") if out else "-"),
            ("Stereo Correlation", f"{inp.stereo_correlation:.3f}", fmt(f"{out.stereo_correlation:.3f}") if out else "-"),
            (
                "Processing Time / RTF",
                "-",
                f"{self.last_result.processing_time_sec:.3f}s (RTF {self.last_result.realtime_factor:.3f})"
                if self.last_result
                else "-",
            ),
        ]
        for row in rows:
            self.tree.insert("", "end", values=row)

    def _draw_waveform(self) -> None:
        self.canvas.delete("all")
        if self.original_audio is None:
            return
        w = max(400, self.canvas.winfo_width())
        h = max(140, self.canvas.winfo_height())
        mid_y = h * 0.5
        bins = min(w, 600)

        def draw_env(samples: np.ndarray, color: str) -> None:
            mono = np.mean(np.abs(samples), axis=1)
            step = max(1, mono.shape[0] // bins)
            usable = (mono.shape[0] // step) * step
            peaks = np.max(mono[:usable].reshape(-1, step), axis=1)
            pts: list[float] = []
            for i, p in enumerate(peaks):
                x = (i / max(1, len(peaks) - 1)) * w
                y = mid_y - p * (h * 0.42)
                pts.extend([x, y])
            if len(pts) >= 4:
                self.canvas.create_line(*pts, fill=color, width=1.5)

        draw_env(self.original_audio.samples, "#6c788a")
        if self.last_result is not None:
            draw_env(self.last_result.output_audio.samples, "#4da6ff")
            conf = self.last_result.separation.dialogue_confidence
            step = max(1, conf.shape[0] // bins)
            usable = (conf.shape[0] // step) * step
            c_vals = np.mean(conf[:usable].reshape(-1, step), axis=1)
            pts_c: list[float] = []
            for i, c in enumerate(c_vals):
                x = (i / max(1, len(c_vals) - 1)) * w
                y = h - 8.0 - c * (h * 0.35)
                pts_c.extend([x, y])
            if len(pts_c) >= 4:
                self.canvas.create_line(*pts_c, fill="#4cd98c", width=1.5)

    def _poll_playback(self) -> None:
        self.pos_label.configure(text=f"{self.player.position_seconds:.2f} s")
        self.root.after(100, self._poll_playback)

    def _on_close(self) -> None:
        self.player.stop()
        self.root.destroy()


def main() -> None:  # pragma: no cover
    root = tk.Tk()
    ClearVoiceLabApp(root)
    root.mainloop()


if __name__ == "__main__":  # pragma: no cover
    main()
