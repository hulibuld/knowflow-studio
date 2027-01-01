"""CLI subcommands for `knowflow ref` (M2-1 Local Import Manifest & status; M2-2 analyze-account & analyze-video)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from backend.core.telemetry import CostBudgetExceededError
from backend.providers.asr.base import AsrError
from backend.ref.analyze_account import (
    MAX_ACCOUNT_TRANSCRIPTS,
    RefAnalysisError,
    analyze_account_transcripts,
)
from backend.ref.analyze_video import analyze_video_file
from backend.ref.manifest import (
    RefManifestError,
    load_import_manifest,
    scan_and_update_manifest,
)


def _emit_error(code: str, message: str, *, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"ok": False, "error_code": code, "message": message}, ensure_ascii=False, indent=2))
    else:
        print(f"ERROR: {code}: {message}", file=sys.stderr)
    return 1


def _cmd_ref_import_manifest(args: argparse.Namespace) -> int:
    try:
        res = scan_and_update_manifest(
            Path(args.source_dir),
            manifest_path=Path(args.manifest) if args.manifest else None,
            manifest_id=args.manifest_id,
            language=args.language,
            prune_missing=bool(args.prune_missing),
        )
    except RefManifestError as exc:
        return _emit_error(exc.code, exc.message, as_json=bool(args.json))
    except (AsrError, CostBudgetExceededError) as exc:
        return _emit_error(getattr(exc, "code", "REF_ERROR"), str(exc), as_json=bool(args.json))

    payload: Dict[str, Any] = {
        "ok": True,
        "manifest_path": str(res.manifest_path),
        "manifest_id": res.manifest.manifest_id,
        "total_items": len(res.manifest.items),
        "status_counts": res.manifest.status_counts(),
        "added_count": len(res.added_ids),
        "updated_count": len(res.updated_ids),
        "unchanged_count": len(res.unchanged_ids),
        "missing_rel_paths": res.missing_rel_paths,
        "pruned_count": len(res.pruned_ids),
        "warnings": res.warnings,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"Import Manifest OK: {res.manifest_path} | total={payload['total_items']} "
            f"(+{payload['added_count']} added, ~{payload['updated_count']} updated, "
            f"={payload['unchanged_count']} unchanged, -{payload['pruned_count']} pruned)"
        )
        for w in res.warnings:
            print(f"  WARN: {w}")
    return 0


def _cmd_ref_status(args: argparse.Namespace) -> int:
    try:
        manifest = load_import_manifest(Path(args.manifest))
    except RefManifestError as exc:
        return _emit_error(exc.code, exc.message, as_json=bool(args.json))

    payload = {
        "ok": True,
        "manifest_id": manifest.manifest_id,
        "schema_version": manifest.schema_version,
        "updated_at": manifest.updated_at,
        "total_items": len(manifest.items),
        "status_counts": manifest.status_counts(),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        sc = payload["status_counts"]
        print(
            f"Manifest {manifest.manifest_id}: total={payload['total_items']} | "
            f"pending={sc['pending']} transcribed={sc['transcribed']} analyzed={sc['analyzed']} "
            f"failed={sc['failed']} skipped={sc['skipped']}"
        )
    return 0


def _cmd_ref_analyze_account(args: argparse.Namespace) -> int:
    try:
        res = analyze_account_transcripts(
            Path(args.source_dir),
            output_path=Path(args.output) if args.output else None,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            profile_name=args.profile_name,
            max_transcripts=args.max_transcripts,
        )
    except (RefAnalysisError, RefManifestError) as exc:
        return _emit_error(exc.code, exc.message, as_json=bool(args.json))
    except CostBudgetExceededError as exc:
        return _emit_error(getattr(exc, "code", "COST_BUDGET_EXCEEDED"), str(exc), as_json=bool(args.json))
    except ValueError as exc:
        return _emit_error("REF_INVALID_ARGUMENT", str(exc), as_json=bool(args.json))

    ws = res.writing_style
    payload: Dict[str, Any] = {
        "ok": True,
        "output_path": str(res.output_path),
        "profile_name": res.profile_name,
        "transcript_count": res.transcript_count,
        "skipped_count": res.skipped_count,
        "hook_style": ws["hook_style"],
        "target_chars_per_sec": ws["target_chars_per_sec"],
        "max_beat_chars": ws["max_beat_chars"],
        "data_citation_density_per_1000_chars": ws["data_citation_density_per_1000_chars"],
        "data_density_tier": ws["data_density_tier"],
        "cost_usd": res.cost_usd,
        "warnings": res.warnings,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"Account Style OK: {res.output_path} | transcripts={res.transcript_count} "
            f"| hook={ws['hook_style']} | cps={ws['target_chars_per_sec']} "
            f"| max_beat_chars={ws['max_beat_chars']} | data_density={ws['data_citation_density_per_1000_chars']}/1k ({ws['data_density_tier']})"
        )
        for w in res.warnings:
            print(f"  WARN: {w}")
    return 0


def _cmd_ref_analyze_video(args: argparse.Namespace) -> int:
    try:
        res = analyze_video_file(
            Path(args.media_path),
            output_dir=Path(args.output_dir) if args.output_dir else None,
            asr_backend=args.asr_backend,
            language=args.language,
            prod=bool(args.prod),
            max_cost_usd=args.max_cost_usd,
            keep_audio=bool(args.keep_audio),
            manifest_path=Path(args.manifest) if args.manifest else None,
            item_id=args.item_id,
        )
    except (RefAnalysisError, RefManifestError, AsrError) as exc:
        return _emit_error(exc.code, exc.message, as_json=bool(args.json))
    except CostBudgetExceededError as exc:
        return _emit_error(getattr(exc, "code", "COST_BUDGET_EXCEEDED"), str(exc), as_json=bool(args.json))
    except ValueError as exc:
        return _emit_error("REF_INVALID_ARGUMENT", str(exc), as_json=bool(args.json))

    payload: Dict[str, Any] = {
        "ok": True,
        "source_path": str(res.source_path),
        "output_dir": str(res.output_dir),
        "transcript_json_path": str(res.transcript_json_path),
        "transcript_srt_path": str(res.transcript_srt_path),
        "analysis_json_path": str(res.analysis_json_path),
        "asr_provider": res.transcript.provider,
        "asr_model": res.transcript.model,
        "duration_ms": res.transcript.duration_ms,
        "segment_count": len(res.transcript.segments),
        "section_count": len(res.analysis["sections"]),
        "hook_style": res.analysis["opening_hook"]["hook_style"],
        "cost_usd": float(res.transcript.cost_usd),
        "manifest_updated": res.manifest_updated,
        "warnings": res.warnings,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"Video Analysis OK: {res.analysis_json_path} | duration={res.transcript.duration_ms}ms "
            f"| segments={payload['segment_count']} | sections={payload['section_count']} "
            f"| hook={payload['hook_style']} | cost=${payload['cost_usd']:.4f}"
        )
        for w in res.warnings:
            print(f"  WARN: {w}")
    return 0


def add_ref_subparser(subparsers: argparse._SubParsersAction) -> None:
    p_ref = subparsers.add_parser(
        "ref",
        help="Platform-agnostic local reference import & analysis (`import-manifest`, `status`, `analyze-account`, `analyze-video`)",
    )
    ref_sub = p_ref.add_subparsers(dest="ref_command", required=True)

    p_imp = ref_sub.add_parser(
        "import-manifest",
        help="Scan a local directory and create/incrementally update import_manifest.json",
    )
    p_imp.add_argument("source_dir", type=str, help="Local directory containing transcripts, audio, or video")
    p_imp.add_argument("--manifest", type=str, default=None, help="Override output import_manifest.json path")
    p_imp.add_argument("--manifest-id", type=str, default=None, help="Optional stable manifest_id")
    p_imp.add_argument("--language", type=str, default="zh", help="Default language tag for new items (default: zh)")
    p_imp.add_argument("--prune-missing", action="store_true", help="Remove items no longer present on disk")
    p_imp.add_argument("--json", action="store_true", help="Emit JSON output")
    p_imp.set_defaults(func=_cmd_ref_import_manifest)

    p_st = ref_sub.add_parser(
        "status",
        help="Show checkpoint status counts for an existing import_manifest.json",
    )
    p_st.add_argument("manifest", type=str, help="Path to import_manifest.json")
    p_st.add_argument("--json", action="store_true", help="Emit JSON output")
    p_st.set_defaults(func=_cmd_ref_status)

    p_acc = ref_sub.add_parser(
        "analyze-account",
        help="Analyze 1-50 local transcripts and generate Stage-2-compatible writing_style.yaml",
    )
    p_acc.add_argument("source_dir", type=str, help="Local directory containing 1-50 transcript files (.md/.txt/.srt/.vtt)")
    acc_out_grp = p_acc.add_mutually_exclusive_group()
    acc_out_grp.add_argument("--output-dir", type=str, default=None, help="Directory to write writing_style.yaml (usable as --style-profile)")
    acc_out_grp.add_argument("--output", type=str, default=None, help="Explicit output path for writing_style.yaml")
    p_acc.add_argument("--profile-name", type=str, default=None, help="Optional profile_name in writing_style.yaml")
    p_acc.add_argument(
        "--max-transcripts",
        type=int,
        default=MAX_ACCOUNT_TRANSCRIPTS,
        help=f"Maximum transcripts to analyze (1-{MAX_ACCOUNT_TRANSCRIPTS}, default {MAX_ACCOUNT_TRANSCRIPTS})",
    )
    p_acc.add_argument("--json", action="store_true", help="Emit JSON output")
    p_acc.set_defaults(func=_cmd_ref_analyze_account)

    p_vid = ref_sub.add_parser(
        "analyze-video",
        help="Extract audio (if video), transcribe via asr_backend, and emit structural breakdown",
    )
    p_vid.add_argument("media_path", type=str, help="Path to local audio or video file")
    p_vid.add_argument("--output-dir", type=str, default=None, help="Output directory for transcript.json, transcript.srt, video_analysis.json")
    p_vid.add_argument("--asr-backend", type=str, default=None, help="Override KNOWFLOW_ASR_BACKEND (openai_compat, qwen3_asr, dev_stub)")
    p_vid.add_argument("--language", type=str, default="zh", help="Language hint for ASR (default: zh)")
    p_vid.add_argument("--max-cost-usd", type=float, default=None, help="Maximum allowed USD spend for ASR call")
    p_vid.add_argument("--prod", action="store_true", help="Production mode (forbids dev_stub ASR)")
    p_vid.add_argument("--keep-audio", action="store_true", help="Keep extracted audio track in output_dir")
    p_vid.add_argument("--manifest", type=str, default=None, help="Optional import_manifest.json to update item status to analyzed")
    p_vid.add_argument("--item-id", type=str, default=None, help="Optional explicit item_id in import_manifest.json")
    p_vid.add_argument("--json", action="store_true", help="Emit JSON output")
    p_vid.set_defaults(func=_cmd_ref_analyze_video)
