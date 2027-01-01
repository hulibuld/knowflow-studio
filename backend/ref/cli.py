"""CLI subcommands for `knowflow ref` (M2-1 Local Import Manifest & status; extensible for M2-2/M2-3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from backend.core.telemetry import CostBudgetExceededError
from backend.providers.asr.base import AsrError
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


def add_ref_subparser(subparsers: argparse._SubParsersAction) -> None:
    p_ref = subparsers.add_parser(
        "ref",
        help="Platform-agnostic local reference import & analysis (`import-manifest`, `status`, ...)",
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
