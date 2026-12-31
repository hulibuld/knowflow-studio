# KnowFlow Studio

Local-First AI automated popular-science explainer video workflow (MIT License).

## Current Status

- **Spike 0 (`S0-1`)**: Offline TN + polyphone + Banded-LCS + SmartSub pipeline implemented and unit-tested (`spikes/s0_1_tn_lcs/`); `--live` Fish Audio + Qwen3-ForcedAligner verification pending target API/GPU run.
- **Milestone 0 (`M0-1` .. `M0-4`)**: Core scaffolding, Pydantic v2 schemas, atomic storage + `list_jobs`, cross-platform `JobLock` & `ProcessTreeGuard`, `HardwareProbe v2` (`knowflow doctor`), `knowflow setup`, named `Scrubber`, `CostGuard` (`--max-cost-usd`), and `OpenAICompatClient` (including local Ollama support) implemented and verified.
- **ADR-001 (`docs/adr/001-render-stack.md`)**: `Proposed` pending live `S0-2` render stack benchmark.

## Quickstart

```bash
# Lightweight core install (zero Torch / zero Chromium)
pip install -e ".[dev]"

# Inspect host FFmpeg (libass + loudnorm + 1s smoke encode) and cache status
knowflow doctor

# Preview cache asset provisioning plan
knowflow setup --dry-run

# Provision offline CC0 starter audio pack (pink-noise room tone, ambient pad, soft tick)
knowflow setup --skip-render --skip-fonts
```

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled/cached asset licenses (`OFL-1.1`, `CC0-1.0`).
