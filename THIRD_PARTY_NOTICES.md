# Third-Party Notices

KnowFlow Studio (MIT License) relies on or downloads the following third-party software, fonts, and media assets. Each item remains subject to its own license.

## Runtime Assets Downloaded by `knowflow setup` (`~/.cache/knowflow/`)

1. **Noto Sans CJK SC** (`Regular` and `Bold` weights only)
   - License: SIL Open Font License 1.1 (`OFL.txt` stored alongside font files in `~/.cache/knowflow/fonts/`)
   - Source: Google Fonts / notofonts (`noto-cjk`)
   - Verification: Verified via SHA-256 checksums recorded in `~/.cache/knowflow/manifest.json`.
2. **Bundled BGM & SFX Pack**
   - License: Creative Commons Zero 1.0 Universal (CC0 1.0)
   - Verification: Every installed audio asset must have an explicit CC0 license entry in `~/.cache/knowflow/manifest.json`; assets with `unknown` license are blocked in `--prod` mode.

## Core Python Dependencies (Zero-Torch Core)

- **Pydantic v2** — MIT License
- **filelock** — The Unlicense
- **PyYAML** — MIT License
- **ruamel.yaml** — MIT License

## Host System & Optional Dependencies

- **FFmpeg / ffprobe** (with `libass` and `loudnorm`) — LGPL v2.1+ / GPL (host-installed, invoked as external subprocess).
- **Playwright / Chromium** (`[render-playwright]`, preset primary stack pending S0-2) — Apache-2.0 / BSD-3-Clause.
- **Qwen3-ForcedAligner / Qwen3-ASR** (`[aligner]` / `[asr]`) — Apache-2.0 (installed only on GPU/Apple Silicon alignment nodes, never required in `core`).
- **Edge-TTS** (`[dev]` only) — LGPL-3.0; strictly restricted to development smoke tests (`DEV_POLYPHONE_BYPASSED`).
- **Fish Audio API / OpenAI-compatible LLM & ASR APIs** — Commercial/hosted third-party services accessed via user-supplied API keys.
