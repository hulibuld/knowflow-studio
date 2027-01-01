---
name: knowflow
description: Thin CLI JSON I/O wrapper for KnowFlow Studio (`run`, `retake`, `ref`) with verbatim error-code passthrough for local-first popular-science video production and reference analysis.
version: 1.1.0
license: MIT
---

# KnowFlow Studio Agent Skill (`knowflow`)

Thin CLI JSON I/O wrapper over KnowFlow Studio's local-first production pipeline and platform-agnostic reference analyzer.

## Core Contract

1. **CLI-Only Boundary**: Always invoke KnowFlow through its CLI (`knowflow ... --json` or `python3 -m backend.cli.main ... --json`) or the bundled JSON dispatcher (`python3 skills/knowflow/scripts/run_json.py`). Never mutate compiled artifacts (`02_script_compiled.json`, `03_storyboard_compiled.json`, `05_timeline_compiled.json`, `06_render_manifest.json`) by hand.
2. **Pure JSON I/O**: Always pass `--json` so stdout emits a single machine-readable JSON object.
3. **Verbatim Error-Code Passthrough**: Whenever any subcommand fails (`exit_code != 0` or `"ok": false`), surface the exact `error_code` and `message` without rewriting, swallowing, or inventing error codes.
4. **Local-First & Compliance**: Only operate on user-provided local files and directories. Never scrape or crawl third-party platforms, never bypass `--prod` guards when running production jobs, and never echo API keys or secrets.

## JSON Envelope Contract

- **Success (`exit_code == 0`)**:
  ```json
  {
    "ok": true
  }
  ```
  Plus command-specific fields documented below.
- **Failure (`exit_code != 0`)**:
  ```json
  {
    "ok": false,
    "error_code": "<EXACT_ERROR_CODE>",
    "message": "<human-readable diagnostic>"
  }
  ```
- **Exit Codes**:
  - `0`: Command succeeded (`ok: true`).
  - `1`: Domain / pipeline / validation / budget error (`ok: false`, exact `error_code`).
  - `2`: CLI argument or skill request schema error (`CLI_USAGE_ERROR` / `SKILL_INVALID_REQUEST` / `SKILL_UNKNOWN_ACTION`).
  - `124`: Subprocess timeout (`SKILL_TIMEOUT`).

## Supported Commands

### 1. `run` — Full Pipeline or Offline Demo

Invoke directly:

```bash
knowflow run --demo --job-dir jobs/demo_science --json
knowflow run path/to/01_source.md --job-dir jobs/my_ep --style-profile profiles/editorial --json
```

Supported flags:
- Positional: `input` (optional path to `01_source.md` or `02_script.md`)
- `--demo`, `--fixture-dir <dir>`, `--job-dir <dir>`
- `--from-stage <stage>`, `--until-stage <stage>` (`s2_script` .. `s6_export`)
- `--style-profile <dir>`, `--prod`, `--allow-fast-beat`, `--allow-degraded`
- `--voice-provider {fish_audio,edge_tts}`, `--voice-id <id>`
- `--aligner-provider {qwen3_aligner,synthetic_dev}`, `--aligner-url <url>`
- `--render-stack {playwright-cdp,stub_dev}`, `--scale <float>`, `--fps <int>`, `--no-hardsub`
- `--bgm <path>`, `--bgm-gain-db <float>`, `--max-cost-usd <float>`, `--force`, `--no-fail-on-qa`
- `--json` (required by this skill)

Success JSON fields: `ok`, `job_id`, `job_dir`, `demo_mode`, `demo_replay_notice`, `replayed_stages`, `executed_stages`, `skipped_stages`, `qa_passed`, `final_mp4_path`, `warnings`, `elapsed_s`.

### 2. `retake` — Dual-Hash Single-Chapter Retake

Invoke directly:

```bash
knowflow retake --chapter ch01 --job-dir jobs/my_ep --sync-storyboard --json
```

Supported flags:
- Required: `--chapter <id>` (e.g. `ch01`), `--job-dir <dir>`
- Optional: `--sync-storyboard`, `--style-profile <dir>`, `--prod`, `--allow-fast-beat`, `--allow-degraded`, `--voice-provider {fish_audio,edge_tts}`, `--voice-id <id>`, `--aligner-provider {qwen3_aligner,synthetic_dev}`, `--aligner-url <url>`, `--render-stack {playwright-cdp,stub_dev}`, `--scale <float>`, `--fps <int>`, `--no-hardsub`, `--bgm <path>`, `--bgm-gain-db <float>`, `--max-cost-usd <float>`, `--force`, `--no-fail-on-qa`, `--json`

Success JSON fields: `ok`, `job_id`, `job_dir`, `target_chapter`, `audio_hash_changed`, `visual_hash_changed`, `audio_dur_changed`, `synced_storyboard`, `dirty_stages`, `executed_stages`, `skipped_stages`, `preserved_chapters`, `dirty_non_target_chapters`, `qa_passed`, `final_mp4_path`, `warnings`, `elapsed_s`.

### 3. `ref` — Platform-Agnostic Local Reference Import & Analysis

Five subcommands, all supporting `--json`:

1. **`ref import-manifest <source_dir>`**
   - Flags: `--manifest <path>`, `--manifest-id <id>`, `--language <lang>`, `--prune-missing`, `--json`
   - Success fields: `ok`, `manifest_path`, `manifest_id`, `total_items`, `status_counts`, `added_count`, `updated_count`, `unchanged_count`, `missing_rel_paths`, `pruned_count`, `warnings`
2. **`ref status <manifest>`**
   - Flags: `--json`
   - Success fields: `ok`, `manifest_id`, `schema_version`, `updated_at`, `total_items`, `status_counts`
3. **`ref analyze-account <source_dir>`**
   - Flags: `--output-dir <dir>` | `--output <path>`, `--profile-name <name>`, `--max-transcripts <1-50>`, `--json`
   - Success fields: `ok`, `output_path`, `profile_name`, `transcript_count`, `skipped_count`, `hook_style`, `target_chars_per_sec`, `max_beat_chars`, `data_citation_density_per_1000_chars`, `data_density_tier`, `cost_usd`, `warnings`
4. **`ref analyze-video <media_path>`**
   - Flags: `--output-dir <dir>`, `--asr-backend <backend>`, `--language <lang>`, `--max-cost-usd <float>`, `--prod`, `--keep-audio`, `--manifest <path>`, `--item-id <id>`, `--json`
   - Success fields: `ok`, `source_path`, `output_dir`, `transcript_json_path`, `transcript_srt_path`, `analysis_json_path`, `asr_provider`, `asr_model`, `duration_ms`, `segment_count`, `section_count`, `hook_style`, `cost_usd`, `manifest_updated`, `warnings`
5. **`ref analyze-visual <video_path>`**
   - Flags: `--output-dir <dir>` | `--output <path>`, `--transcript <path>`, `--profile-name <name>`, `--vlm-backend <backend>`, `--max-cost-usd <float>`, `--prod`, `--interval-s <float>`, `--max-frames <1-60>`, `--max-long-edge <128-768>`, `--scdet-threshold <float>`, `--keep-frames`, `--manifest <path>`, `--item-id <id>`, `--json`
   - Success fields: `ok`, `source_path`, `output_dir`, `visual_rhythm_path`, `visual_analysis_path`, `duration_s`, `frame_count`, `uniform_frame_count`, `scdet_frame_count`, `estimated_visual_change_s`, `clamped_visual_change_s`, `rhythm_clamped_to_floor`, `vlm_provider`, `vlm_model`, `cost_usd`, `manifest_updated`, `warnings`

## Thin JSON-in / JSON-out Dispatcher (`scripts/run_json.py`)

Agents that prefer structured JSON input over shell flag assembly can invoke the bundled pure-stdlib wrapper:

```bash
python3 skills/knowflow/scripts/run_json.py --request '{
  "action": "ref",
  "subcommand": "import-manifest",
  "args": {
    "source_dir": "refs/my_channel",
    "language": "zh"
  }
}'
```

Or pipe JSON via `stdin`:

```bash
printf '%s' '{"action":"retake","args":{"chapter":"ch01","job_dir":"jobs/ep01","sync_storyboard":true}}' \
  | python3 skills/knowflow/scripts/run_json.py
```

The wrapper strictly validates the request against the allowed `run` / `retake` / `ref` schema, invokes `python -m backend.cli.main ... --json` with `shell=False` (preventing shell/flag injection), and passes through the CLI's JSON payload, `error_code`, and exit code verbatim.

## Common Error Codes (Pass Through Verbatim)

| Error Code | Meaning & Action |
| --- | --- |
| `PIPELINE_MISSING_ARGS` | `run` invoked without `--demo`, `input`, or `--job-dir`. |
| `PIPELINE_INVALID_STAGE` | Invalid `--from-stage` or `--until-stage` value. |
| `REF_SYMLINK_FORBIDDEN` | Input or output path (or ancestor) is a symlink; use a real local path. |
| `REF_MANIFEST_NOT_FOUND` | Target `import_manifest.json` does not exist; run `ref import-manifest` first. |
| `REF_FFPROBE_MISSING` / `REF_VIDEO_PROBE_FAILED` | Missing `ffprobe`/`ffmpeg` or corrupt media input. |
| `DEV_ASR_FORBIDDEN_IN_PROD` / `DEV_VLM_FORBIDDEN_IN_PROD` | `--prod` blocks `dev_stub`; configure a real backend. |
| `VLM_UNSAFE_ENDPOINT` / `ASR_INVALID_ENDPOINT` | Endpoint URL failed SSRF or query/fragment safety validation. |
| `COST_BUDGET_EXCEEDED` | Estimated or actual API spend exceeded `--max-cost-usd`. |
| `SKILL_UNKNOWN_ACTION` / `SKILL_INVALID_REQUEST` | Invalid JSON envelope, unknown action/subcommand, or unsupported argument type. |
| `SKILL_TIMEOUT` | CLI subprocess exceeded `timeout_s` (exit code `124`). |
