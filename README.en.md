# KnowFlow Studio

[中文](README.md) | **English**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hulibuld/knowflow-studio/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

**KnowFlow Studio** is a **local-first**, source-editable AI popular-science explainer video workflow released under the MIT License. It decomposes end-to-end production — *source document → script compilation → storyboard compilation → chapter TTS → forced alignment & subtitles → deterministic visual rendering → mastering & 6-gate QA* — into an auditable pipeline with chapter-level `retake`, platform-agnostic reference analysis (`knowflow ref`), and a cross-platform Agent Skill (`skills/knowflow/`).

## Quickstart (4 Steps)

The core package requires **zero PyTorch** and **zero headless browser** dependencies, installs in under 60 seconds, and runs an offline end-to-end demo with no API keys:

```bash
# 1. Install core dependencies (uv + lockfile recommended; add `--extra dev` for tests, or use `pip install -e ".[dev]"`)
uv sync --frozen

# 2. Prepare offline CC0 base audio pack (preview plan first with `--dry-run`)
uv run knowflow setup --skip-render --skip-fonts

# 3. Verify host FFmpeg (libass / loudnorm / 1s smoke encode) and cache status (exit code 1 is expected when fonts are skipped; offline demo still runs)
uv run knowflow doctor

# 4. Run zero-API-key offline demo (replays S2–S4 fixtures; executes real S5 alignment + S6 render & 6-gate QA)
uv run knowflow run --demo --job-dir ./jobs/demo_out
```

> **Platform & Python notes**: On Windows PowerShell / `cmd.exe`, run `uv sync --frozen` and `uv run knowflow ...` directly (or activate `.venv\Scripts\activate` and invoke `knowflow ...`). The core package supports Python `>=3.10` (including 3.15); for optional local speech extras (`--extra asr` / `--extra aligner`, which depend on `qwen-asr==0.0.6` and `nagisa==0.2.11`), use Python `3.11–3.14` (for example `uv sync --python 3.12 --extra asr`). If your host FFmpeg lacks `libass`, `--demo` automatically falls back to sidecar subtitles (`--no-hardsub`) and still exports `final.mp4` + `captions.ass` / `captions.srt`.

### Common Workflow Commands

```bash
# Launch the local 4-step visual studio (zero-build, no npm required; open http://127.0.0.1:8765)
knowflow ui

# Run the full pipeline (dev mode)
knowflow run --job-dir ./jobs/my_project

# Retake only a single modified chapter (dual-hash invalidation skips untouched stages)
knowflow retake --job-dir ./jobs/my_project --chapter ch02

# Platform-agnostic reference analysis: import local folder → extract pacing → inject `--style-profile`
knowflow ref import-manifest ./local_refs --manifest ./refs/import_manifest.json
knowflow ref analyze-account ./local_refs --output-dir ./refs/style_profile
knowflow run --job-dir ./jobs/my_project --style-profile ./refs/style_profile

# Invoke via thin Agent Skill JSON-in / JSON-out wrapper (macOS / Linux / Windows)
python skills/knowflow/scripts/run_json.py --request '{"action":"run","args":{"demo":true,"job_dir":"./jobs/skill_demo"}}'
```

## Local Visual Studio Console (`knowflow ui`)

Run `knowflow ui` to start a pure-stdlib, loopback-only local studio at `http://127.0.0.1:8765` with a built-in zero-build 4-step UI (**no Node.js / npm required**; if you build the React/Vite app under `frontend/` via `npm install && npm run build`, the server automatically prioritizes `frontend/dist/`):

1. **Step 1 — Drag & Drop Materials**: Create new projects and drag local reference videos, images, or notes directly into `jobs/<job_id>/assets/` with live thumbnails and preview.
2. **Step 2 — Script & Storyboard Editor**: Edit `02_script.md` (with live character count & pacing estimate) and `03_storyboard.yaml` (toggle between visual beat cards and raw YAML), then save and generate in one click.
3. **Step 3 — Cinema Preview & Single-Chapter Retake**: HTTP 206 Range video playback, 6-gate plain-language QA cards, and single-chapter retake; offline `--demo` mode now uses an upgraded Pillow + FFmpeg animated knowledge-card renderer.
4. **Step 4 — Generated Asset Library**: Categorized browser for final MP4s, SRT/ASS subtitles, scripts/storyboards, chapter WAV audio, and reference assets with one-click preview and download.

## 3-Minute Explainer Showcase

The repository includes its first reproducible 3-minute explainer project: **[175 Years of Global Climate Observation: From Surface Stations to Satellite Remote Sensing](examples/first_3min_video/README.md)** ([`examples/first_3min_video/final.mp4`](examples/first_3min_video/final.mp4)).

- **Structure & Primitives**: 6 chapters (`ch01`–`ch06`), 18 beats, exercising all 5 core visual primitives (`editorial_card`, `timeline_cycle`, `data_chart`, `split_compare`, `evidence_doc`).
- **Measured Output Metrics** (from `examples/first_3min_video/qa_report.json` & `06_export_manifest.json`):
  - **Duration & Container**: `180.0s` (6 × `30.0s`), `960x540`, `yuv420p`, CFR `30.00 fps`, `+faststart` (~`4.5 MB`).
  - **Master Loudness**: `48000 Hz` stereo, two-pass `loudnorm` at `I = -16.00 LUFS`, `TP = -7.93 dBTP` (`linear`).
  - **6-Gate Master QA**: `qa_passed = true` (`0.0ms` A/V sync drift, zero unplanned black frames or silence gaps, all 74 `check_frames` across 18 beats passed with zero overflow/collision, dual AI disclosure & license gate `PASS`; offline `stub_dev` static frames trigger one expected `QA#5 WARN`).
- **Transparency Note**: The checked-in sample was built completely offline using deterministic dev backends (`offline_synth_dev`, `synthetic_dev`, `stub_dev` at `scale=0.5`, `--no-hardsub`) for zero-key reproducibility. See [`examples/first_3min_video/README.md`](examples/first_3min_video/README.md) for the `--prod` command using live Fish Audio, Qwen3-ForcedAligner, and 1080p Playwright-CDP rendering.

## 3-Domain Public Corpus Benchmark

Reproducible harness: [`benchmarks/harness.py`](benchmarks/harness.py) · Checked-in report: [`examples/demo_runs/benchmark_v1/benchmark_report.md`](examples/demo_runs/benchmark_v1/benchmark_report.md). Evaluated across 3 fixed public-domain corpora — **Economics Data** (`01_economics_data`), **History Timeline** (`02_history_timeline`), and **Social Science Literature** (`03_social_science_lit`) — comparing **KnowFlow (`--style-profile`)** against **Naive Baseline**:

| Metric | KnowFlow (`--style-profile`) | Naive Baseline | Delta |
| --- | ---: | ---: | ---: |
| End-to-End Compile Gate Pass Rate | **100.0%** | 0.0% | +100.0 pp |
| Short-Beat Violations (`< 3.5s`) | **0** | 3 | -3 |
| Layout Diversity Pass Rate | **100.0%** | 0.0% | +100.0 pp |
| Numeric / Historical Fact Fidelity | **100.0%** (14/14) | 0.0% (0/14) | +100.0 pp |
| `data_chart` Grounding Pass Rate | **100.0%** (2/2) | 0.0% (0/2) | +100.0 pp |
| 3-gram Containment Gate Pass Rate (`<= 60%`) | **100.0%** | 0.0% | +100.0 pp |
| Mean Non-Exempt 3-gram Containment (lower is better) | **4.8%** | 95.4% | -90.6 pp |
| Structured Human Checklist Mean (1–5, single-rater) | **4.60** | 1.93 | +2.67 |

> **Methodology & Limitations**:
> 1. **Static Offline Fixtures (`benchmark_v1` Scope)**: The checked-in cases under `benchmarks/cases/` (including Naive Baseline's 0.0% fact fidelity) are hand-authored static offline control fixtures designed to verify deterministic compiler-gate discrimination and scoring reproducibility. Before publishing comparative claims about live model or system quality, replace these static fixtures with paired live LLM generations.
> 2. **Single-Rater Limitation**: Human checklist ratings (`1–5` across 5 dimensions) are recorded by a single evaluator (`rater_count=1`, `single_rater_limitation=True`) and should be interpreted alongside the deterministic engineering, grounding, and containment metrics.

## Platform Support Matrix

| Component / Capability | macOS (`arm64`) | macOS (`x86_64`) | Linux (`x86_64`) | Windows (`x86_64`) | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| **Core CLI & Offline Pipeline** (`core`) | Official | Official | Official | Experimental | Cross-platform `filelock`; POSIX process-group cleanup / Windows `taskkill /T /F` |
| **Local Forced Aligner** (`[aligner]` / `Qwen3-ForcedAligner`) | Official | Remote | Official | Remote | Intel Mac & Windows pass `--aligner-url` to `knowflow run` to call a remote alignment HTTP service |
| **Speech Transcription** (`asr_backend`) | Default | Default | Default | Default | Default `openai_compat` `/audio/transcriptions`; optional `[asr]` local `Qwen3-ASR` |
| **Thin Agent Skill** (`skills/knowflow/`) | Official | Official | Official | Official | Pure stdlib JSON I/O; supports macOS `/tmp`/`/var` OS symlinks & Windows UTF-8 BOM / console fallback |
| **Production Render Stack** (`[render-playwright]`) | Proposed | Proposed | Proposed | Experimental | Playwright+CDP proposed; final lock pending live `S0-2` benchmark in [ADR-001](docs/adr/001-render-stack.md) |

## Compliance & Transparency Notice

- **MIT Open-Source Isolation (Zero Scrapers)**: This repository ships only a neutral [`Local Import Manifest`](docs/local_import_manifest.md) protocol (`import_manifest.json`). It contains **zero platform scrapers, credential harvesters, or anti-bot orchestration**. Users prepare their own legally obtained local reference assets outside this repository.
- **Voice Consent & Dual AI Disclosure**: Production voice cloning requires explicit `--confirm-voice-consent` attestation persisted to disk. Exported videos enforce dual AI disclosure (visible on-screen badge + MP4 container metadata), verified by `QA#6`.
- **Hard Cost Guardrails & Secret Scrubbing**: Paid LLM / ASR / VLM / TTS calls enforce pre-call and cumulative `--max-cost-usd` circuit breakers; logs and error payloads pass through a named `Scrubber` that redacts API keys, tokens, Authorization headers, and local username paths.
- **Third-Party Assets**: Cached fonts (`Noto Sans CJK SC` `Regular`/`Bold`, `OFL-1.1`) and CC0 audio packs (`CC0-1.0`) with SHA-256 verification are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Architecture Docs & Tests

- **Architecture Decision Records (ADRs)**:
  - [ADR-001: Render Stack Selection (Playwright+CDP vs Remotion)](docs/adr/001-render-stack.md)
  - [ADR-002: Dual-Hash Cascade Invalidation & Cross-Platform `filelock`](docs/adr/002-dual-hash-and-filelock.md)
  - [ADR-003: Deterministic TN, Polyphone Overrides & Banded-LCS Alignment](docs/adr/003-tn-polyphone-and-lcs-alignment.md)
  - [ADR-004: Dual AI Disclosure & MIT Import Isolation](docs/adr/004-ai-disclosure-and-mit-isolation.md)
- **Protocol & Skill Docs**: [`Local Import Manifest`](docs/local_import_manifest.md) · [`Agent Skill Spec`](skills/knowflow/SKILL.md)
- **Running Tests Locally**:

```bash
# Run full unit test suite (M0–M3)
python -m unittest discover -s tests -p "test_*.py"

# Reproduce the 3-domain offline benchmark
python -m benchmarks.run_benchmark --output-dir ./jobs/bench_check --json
```

## License

Released under the [MIT License](LICENSE).
