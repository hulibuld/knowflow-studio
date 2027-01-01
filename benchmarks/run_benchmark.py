"""CLI entrypoint for M2-4 Fixed 3-Domain Public Corpus Benchmark Harness."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from benchmarks.harness import BENCHMARK_CORPORA, BenchmarkError, run_benchmark_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.run_benchmark",
        description="Run KnowFlow Studio fixed 3-domain public corpus Benchmark Harness (KnowFlow vs Naive Baseline).",
    )
    parser.add_argument(
        "--benchmarks-dir",
        default=None,
        help="Path to benchmarks root directory (defaults to repo benchmarks/).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write benchmark_report.json and benchmark_report.md.",
    )
    parser.add_argument(
        "--style-profile",
        default=None,
        help="Optional override path for --style-profile directory (defaults to benchmarks/style_profile).",
    )
    parser.add_argument(
        "--corpus",
        action="append",
        dest="corpora",
        default=None,
        help=f"Optional corpus ID filter (repeatable; choices: {', '.join(BENCHMARK_CORPORA)}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output to stdout.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_benchmark_suite(
            benchmarks_dir=args.benchmarks_dir,
            output_dir=args.output_dir,
            style_profile_dir=args.style_profile,
            corpus_ids=args.corpora,
        )
    except BenchmarkError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error_code": exc.code, "message": exc.message}, ensure_ascii=False))
        else:
            print(f"ERROR [{exc.code}]: {exc.message}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defensive fallback
        if args.json:
            print(json.dumps({"ok": False, "error_code": "BENCHMARK_UNEXPECTED_ERROR", "message": str(exc)}, ensure_ascii=False))
        else:
            print(f"ERROR [BENCHMARK_UNEXPECTED_ERROR]: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"ok": True, **report}, ensure_ascii=False, indent=2))
    else:
        agg_kf = report["aggregate"]["knowflow_styled"]
        agg_nv = report["aggregate"]["naive_baseline"]
        print(
            f"Benchmark complete ({report['execution_mode']}, {agg_kf['corpora_count']} corpora):\n"
            f"  KnowFlow (--style-profile): E2E={agg_kf['end_to_end_pass_rate_pct']:.1f}%, "
            f"Fidelity={agg_kf['fact_fidelity_pct']:.1f}%, "
            f"ContainmentPass={agg_kf['containment_pass_rate_pct']:.1f}%, "
            f"Human(1-5, single-rater)={agg_kf['human_checklist_mean_5pt']:.2f}\n"
            f"  Naive Baseline:             E2E={agg_nv['end_to_end_pass_rate_pct']:.1f}%, "
            f"Fidelity={agg_nv['fact_fidelity_pct']:.1f}%, "
            f"ContainmentPass={agg_nv['containment_pass_rate_pct']:.1f}%, "
            f"Human(1-5, single-rater)={agg_nv['human_checklist_mean_5pt']:.2f}"
        )
        if "output_paths" in report:
            print(f"  Reports written: {report['output_paths']['json']} | {report['output_paths']['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
