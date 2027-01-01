# KnowFlow Studio 3-Domain Public Corpus Benchmark Report

- **Generated at**: `2027-01-01T15:20:10Z`
- **Execution mode**: `offline_deterministic` (deterministic Stage-2/Stage-3 compilers & gate calculators on fixed public corpora; no live LLM API calls)
- **Style profile applied (`knowflow_styled`)**: `knowflow_bench_editorial` (`estimated_visual_change_s=2.8s` -> clamped `effective_visual_change_s=3.5s`)
- **Human checklist caveat**: `single_rater_limitation=True` (`rater_count=1`) — Structured 5-dimension checklist evaluated by a single rater (N=1) on fixed public corpora. Scores are subject to single-evaluator bias and do not constitute a statistically powered multi-rater user study; use alongside deterministic engineering/fidelity/containment metrics.

## Aggregate Comparison: KnowFlow (`--style-profile`) vs Naive Baseline

| Metric | KnowFlow (`--style-profile`) | Naive Baseline | Delta |
| --- | ---: | ---: | ---: |
| End-to-End Compile Gate Pass Rate | 100.0% | 0.0% | +100.0 pp |
| Short-Beat Violations (`< 3.5s`) | 0 | 3 | -3 |
| Layout Diversity Pass Rate | 100.0% | 0.0% | +100.0 pp |
| Numeric / Historical Fact Fidelity | 100.0% (14/14) | 0.0% (0/14) | +100.0 pp |
| `data_chart` Grounding Pass Rate | 100.0% (2/2) | 0.0% (0/2) | +100.0 pp |
| 3-gram Containment Gate Pass Rate (`<= 60%`) | 100.0% | 0.0% | +100.0 pp |
| Mean Non-Exempt 3-gram Containment (lower is better) | 4.8% | 95.4% | -90.6 pp |
| Structured Human Checklist Mean (1–5, single-rater) | 4.60 | 1.93 | +2.67 |

## Per-Domain Breakdown

| Domain | Arm | E2E Pass | Layout Diversity | Fact Fidelity | Chart Grounding | Containment Pass (`<=60%`) | Mean Containment | Human Checklist (1–5) |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 经济数据 (`01_economics_data`) | KnowFlow (`--style-profile`) | PASS | PASS | 100.0% | 100.0% | 100.0% | 2.9% | 4.60 |
| 经济数据 (`01_economics_data`) | Naive Baseline | FAIL | FAIL | 0.0% | 0.0% | 0.0% | 100.0% | 2.00 |
| 历史时间线 (`02_history_timeline`) | KnowFlow (`--style-profile`) | PASS | PASS | 100.0% | N/A | 100.0% | 1.7% | 4.60 |
| 历史时间线 (`02_history_timeline`) | Naive Baseline | FAIL | FAIL | 0.0% | N/A | 0.0% | 86.2% | 1.80 |
| 社科文献 (`03_social_science_lit`) | KnowFlow (`--style-profile`) | PASS | PASS | 100.0% | 100.0% | 100.0% | 9.7% | 4.60 |
| 社科文献 (`03_social_science_lit`) | Naive Baseline | FAIL | FAIL | 0.0% | 0.0% | 0.0% | 100.0% | 2.00 |

## Methodology & Limitations

1. **Fixed Public Corpora**: All 3 domains (`01_economics_data`, `02_history_timeline`, `03_social_science_lit`) use fixed public-domain / textbook-verified source texts stored under `benchmarks/corpus/`.
2. **Deterministic Gate Engine**: Every arm is compiled and scored through KnowFlow's real Stage-2 (`s2_script_compiler.py`) and Stage-3 (`s3_storyboard_compiler.py`) compilers, `validate_data_chart_grounding`, `validate_layout_diversity`, and `compute_3gram_containment` (matching Stage-3 `validate_beat_containment` and explicitly exempting valid `evidence_doc.quote_body`).
3. **Single-Rater Limitation**: Human checklist ratings (`1–5` across 5 dimensions) are recorded by a single evaluator (`rater_count=1`, `single_rater_limitation=True`). They provide structured qualitative context rather than a statistically powered multi-rater user study.
4. **Static Offline Fixtures (`benchmark_v1` Scope)**: The checked-in cases under `benchmarks/cases/` (including the Naive Baseline's 0.0% fact fidelity) are hand-authored static offline control fixtures designed to verify deterministic compiler-gate discrimination and scoring reproducibility. Before publishing comparative claims about live model or system quality, replace these static fixtures with paired live LLM generations.
