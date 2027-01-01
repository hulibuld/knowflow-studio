# First 3-Minute Explainer Video Example (`examples/first_3min_video`)

**Topic**: 《全球气候观测 175 年：从地面气象站到卫星遥感》  
**Structure**: 6 Chapters (`ch01`–`ch06`), 18 Beats, covering all 5 core primitives (`editorial_card`, `timeline_cycle`, `data_chart`, `split_compare`, `evidence_doc`).

## Verified Output Metrics (`qa_report.json` & `06_export_manifest.json`)

- **Duration**: `180.0s` (3 min 00 sec; 6 × 30.0s chapters)
- **Video Stream**: `960x540`, `yuv420p`, CFR `30.00 fps`, `+faststart` (`final.mp4`, ~4.5 MB)
- **Audio Stream**: `48000 Hz` stereo, two-pass `loudnorm` `I = -16.00 LUFS`, `TP = -7.93 dBTP` (`linear`)
- **Subtitles**: SmartSub sidecars `captions.ass` & `captions.srt`
- **6-Item QA Gate**: `qa_passed = true`
  - QA#1 (`av_sync_and_encoding`): `PASS` — AV sync `0.0ms`, `yuv420p`, CFR `30.00fps`, `+faststart`
  - QA#2 (`master_loudness_and_peak`): `PASS` — `I=-16.00 LUFS`, `TP=-7.93 dBTP` (`linear`)
  - QA#3 (`black_frame_and_silence`): `PASS` — Zero unplanned black frames (`>200ms`) and zero abnormal silences (`>1.5s`)
  - QA#4 (`layout_overflow_and_collision`): `PASS` — All 74 `check_frames` across 18 beats passed with zero overflow/collision/missing glyphs
  - QA#5 (`whitelist_aware_freeze`): `WARN` — 1 non-whitelisted static interval (`>2.5s`) expected on offline `stub_dev` static frames
  - QA#6 (`dual_disclosure_and_license`): `PASS` — Dual AI disclosure (visual badge + MP4 metadata) and license gate passed

## Transparency Note & Production Re-Run

This checked-in reproducible example was built completely offline using deterministic dev backends (`offline_synth_dev` 48 kHz audio, `synthetic_dev` aligner, `stub_dev` renderer at `scale=0.5`, `--no-hardsub`) so it can be verified without paid API keys or headless Chromium. To render a full 1080p production version with live Fish Audio TTS, Qwen3-ForcedAligner, and Playwright-CDP + burned-in hardsubs:

```bash
knowflow run --job-dir examples/first_3min_video --prod \
  --voice-provider fish_audio --aligner-provider qwen3_aligner \
  --render-stack playwright-cdp --scale 1.0
```
