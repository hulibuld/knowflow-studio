"""KnowFlow Studio CLI entrypoint (`knowflow setup`, `knowflow doctor`, `knowflow run`, `knowflow retake`, and per-stage commands)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from backend import __version__
from backend.cli.console_server import add_ui_subparser
from backend.cli.setup import add_setup_subparser
from backend.core.asset_pack import add_assets_subparser
from backend.core.hardware import format_doctor_report, report_to_dict, run_hardware_probe
from backend.ref.cli import add_ref_subparser
from backend.stages.orchestrator import add_retake_subparser, add_run_subparser
from backend.stages.s2_script_compiler import add_compile_script_subparser
from backend.stages.s3_storyboard_compiler import add_compile_storyboard_subparser
from backend.stages.s4_voice import add_voice_subparser
from backend.stages.s5_timeline_compiler import add_align_subparser
from backend.stages.s6_edit_qa_export import add_export_subparser
from backend.stages.s6_render import add_render_subparser


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_hardware_probe(
        cache_dir=args.cache_dir,
        run_smoke_encode=not args.no_smoke,
    )
    if args.json:
        print(json.dumps(report_to_dict(report), ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report(report))
    return 0 if report.overall_ready else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knowflow",
        description="KnowFlow Studio — Local-First AI popular-science explainer video workflow",
    )
    parser.add_argument("--version", action="version", version=f"knowflow-studio {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_setup_subparser(subparsers)
    add_assets_subparser(subparsers)
    add_run_subparser(subparsers)
    add_retake_subparser(subparsers)
    add_ref_subparser(subparsers)
    add_compile_script_subparser(subparsers)
    add_compile_storyboard_subparser(subparsers)
    add_voice_subparser(subparsers)
    add_align_subparser(subparsers)
    add_render_subparser(subparsers)
    add_export_subparser(subparsers)
    add_ui_subparser(subparsers)

    p_doc = subparsers.add_parser("doctor", help="Run HardwareProbe v2 & FFmpeg/cache diagnostics")
    p_doc.add_argument("--cache-dir", type=str, default=None, help="Override cache dir")
    p_doc.add_argument("--no-smoke", action="store_true", help="Skip 1s FFmpeg smoke encode")
    p_doc.add_argument("--json", action="store_true", help="Output JSON report")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
