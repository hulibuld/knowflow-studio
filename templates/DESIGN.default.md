# KnowFlow Studio — Default Visual Design System (`DESIGN.default.md`)

This document defines the default visual language and layout guardrails for Stage 3 (`03_storyboard.yaml`) and Stage 6 rendering. Override by placing a custom `DESIGN.md` inside a `--style-profile <dir>` directory.

## 1. Canvas & Safe Zones
- **Resolution**: `1920x1080` (16:9, 30 fps CFR; preview at `0.5x` = `960x540`).
- **SmartSub Bottom Safe Zone**: Reserved dynamically from `subtitle_style.json` × `max_subtitle_lines` (default bottom `160px` clear for 2-line captions). No card, axis label, or citation may enter the subtitle zone.
- **AI Disclosure Badge Zone**: Top-right corner (`right: 36px, top: 28px`, `180x44px` reserved) for mandatory visible AI-generated content disclosure badge.

## 2. Editorial Color Palette (`editorial_light`)
- **Canvas Background**: `#F7F5F0` (warm paper off-white)
- **Card Surface**: `#FFFFFF` with `1px solid #E5E0D5` border and subtle elevation
- **Primary Ink**: `#181A1F` (high-contrast charcoal, WCAG AAA >= 12:1)
- **Secondary Ink**: `#525866` (captions, axes, metadata)
- **Primary Accent**: `#1D4ED8` (editorial cobalt blue for key metrics & active timeline node)
- **Secondary Accent**: `#B45309` (warm amber for callouts, historical highlights, illustrative badge)
- **Semantic Alert / Contrast**: `#B91C1C` (negative delta / contrast column)

## 3. Typography
- **Primary CJK / Sans**: `Noto Sans CJK SC` (`Regular` 400 / `Bold` 700, OFL, bundled in `~/.cache/knowflow/fonts`).
- **Tabular Numerals**: Always enable `font-variant-numeric: tabular-nums` on `data_chart` and `timeline_cycle` dates.
- **No Auto-Shrink Fallback**: Never silently shrink body text below `28px` (1080p) to hide overflow; overflow must trigger Stage 3 Auto-Repair.

## 4. 5+1 Primitive Budgets & Usage Rules
| Primitive | When to Use | Hard Content Budget | Dedup / Grounding Rule |
|---|---|---|---|
| `editorial_card` | Key concept takeaway, mechanism summary | `title <= 14` chars, `subtitle <= 24` chars, `bullets: 1–3` items × `<= 24` chars | 3-gram Containment vs. `beat.spoken` `<= 60%` |
| `timeline_cycle` | Historical chronology, causal/cycle stages | `title <= 16` chars, `nodes: 2–5` (`label <= 12`, `title <= 16`, `detail <= 24`) | Chronological or cyclic progression |
| `split_compare` | Binary contrast, before/after, A vs. B | `title <= 16`, `left/right_heading <= 12`, `1–3` items/side × `<= 24` chars | 3-gram Containment vs. `beat.spoken` `<= 60%` |
| `data_chart` | Quantitative trend or comparison (`bar`/`line`/`area`) | `title <= 18`, `unit_label <= 12`, `points: 2–8` (`label <= 16`, finite `value`) | Every numeric point grounded in `source_quotes[]` (with `unit_scale` & `<= 1%` tolerance) OR explicit `is_illustrative: true` |
| `evidence_doc` | Primary historical text, paper excerpt, official quote | `source_title <= 28`, `quote_body <= 140`, `citation_note <= 32` | `quote_body` explicitly **exempt** from 3-gram Containment |
| `media_stage` | Verified local image/video from `assets/` | `asset_id` tracked in `asset_manifest.json`, `caption <= 28`, `fit: contain\|cover` | `unknown` license warns in `--preview`, blocks in `--prod` |

## 5. Pacing & Motion Rhythm
- **Visual Change Floor**: `effective_visual_change_s >= 3.5s` (default editorial target `4.5s`).
- **Deterministic Frame-Driven Motion**: All animations and chart reveals are pure functions of `frame_idx / fps` (zero wall-clock randomness).
