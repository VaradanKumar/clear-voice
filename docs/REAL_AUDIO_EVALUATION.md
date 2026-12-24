# Real-Audio Evaluation

Milestone 1 is a DSP laboratory baseline, not evidence that ClearVoice improves film dialogue. Use this evaluation before tuning profiles, choosing an AI model, or porting the engine.

## Prepare clips

Use legal, stereo WAV clips of 30–90 seconds. Include at least one clip for each: dialogue under music, dialogue under action, quiet/reverberant speech, scene transition, and music-only audio. Keep each clip's source URL and licence in a copy of `laboratory/real_audio_manifest.example.json`.

The repository now includes four 15-second starter excerpts from *Biscuit: From Stray Dog to Superhero* in `laboratory/real_audio_clips/`. They are CC BY 4.0; retain the attribution: “Biscuit by The Studio (thestudio.io), CC BY 4.0”. They establish the real-source workflow, but are not enough to certify dialogue-under-action performance on their own.

## Current objective audit

The machine audit of the four starter clips found no clipped samples in the bypass or processed versions. True peaks were kept at or below -1 dBTP except in some bypass versions. The listening scorecard records the objective LUFS and true-peak values, but its human preference, intelligibility, naturalness, and artifact fields remain blank.

This objective pass does not complete Milestone 1.5. The milestone remains pending until human A/B/C judgments are recorded and the `summarise-listening` report contains completed ratings.

## Create a blind package

```powershell
.\.venv\Scripts\python.exe -m laboratory.audio_lab.cli create-listening-package `
  laboratory\real_audio_manifest.json `
  --out laboratory\evaluation_reports\real_audio_run
```

This writes randomized `A.wav`, `B.wav`, and `C.wav` versions for bypass, Smart Balance, and Dialogue Boost. Do not open `REVEAL_AFTER_LISTENING.json` until all scorecards are complete. `comparison_report.json` reports loudness, peak, clipping, stereo correlation, and performance only—it is not a speech-quality result.

## Listen and score

Use matched playback volume and replay versions back-to-back if needed. In `listening_scorecard.csv`, choose the A/B/C version that is best overall, most intelligible, and most natural. Enter `NONE` for any comparison where you hear no clear difference; this is a valid completed judgment. Record pumping, music leakage, speech damage, harshness, and a 0–3 artifact severity score.

## Reveal and decide

```powershell
.\.venv\Scripts\python.exe -m laboratory.audio_lab.cli summarise-listening `
  laboratory\evaluation_reports\real_audio_run\listening_scorecard.csv `
  laboratory\evaluation_reports\real_audio_run\REVEAL_AFTER_LISTENING.json `
  --out laboratory\evaluation_reports\real_audio_run\listener_summary.json
```

Do not advance to C++ or a driver based only on objective metrics. Continue tuning only if ClearVoice is consistently preferred for dialogue clips without harming music-only clips; otherwise, use the findings to focus Milestone 2 model evaluation on the observed leakage or overlap failure.
