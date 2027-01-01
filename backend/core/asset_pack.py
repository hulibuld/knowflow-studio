"""FredTalk-inspired local visual/style asset-pack ZIP importer and searchable visual registry."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata
import uuid
import zipfile

from backend.core.storage import atomic_write_json, sha256_file

_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")
DEFAULT_MAX_PACK_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_COMPRESSION_RATIO = 100.0
DEFAULT_MAX_PACK_FILES = 512


class AssetPackError(ValueError):
    """Raised when an asset pack ZIP fails integrity, schema, or security verification."""


@dataclass(frozen=True)
class ImportedAssetPack:
    pack_id: str
    version: str
    kind: str
    archive_sha256: str
    install_dir: Path
    file_count: int
    total_bytes: int


def load_visual_registry(registry_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load the packaged `backend/assets/visual_registry.json` (or custom path)."""
    p = (
        Path(registry_path).expanduser()
        if registry_path is not None
        else Path(__file__).resolve().parents[1] / "assets" / "visual_registry.json"
    )
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Visual registry not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("primitives"), list)
        or not all(isinstance(e, dict) for e in data["primitives"])
    ):
        raise ValueError(f"Invalid visual registry structure in {p}")
    return data


def search_visual_registry(
    query: str,
    *,
    top_k: int = 3,
    registry_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Search visual primitives & variants by Chinese/English semantic query."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
    q = (query or "").strip().lower()
    if not q:
        return []
    reg = load_visual_registry(registry_path)
    q_tokens = [tok for tok in re.split(r"[\s,，、/|+]+", q) if tok]
    scored: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, entry in enumerate(reg["primitives"]):
        score = 0
        kws = [str(k).lower() for k in entry.get("keywords", [])]
        uses = [str(u).lower() for u in entry.get("use_cases", [])]
        label = str(entry.get("label", "")).lower()
        prim = str(entry.get("primitive", "")).lower()
        var = str(entry.get("variant", "")).lower()

        for kw in kws:
            if kw in q:
                score += 5
            elif any(tok in kw or kw in tok for tok in q_tokens):
                score += 3
        for u in uses:
            if any(tok in u for tok in q_tokens):
                score += 2
        if any(tok in label or tok in prim or tok in var for tok in q_tokens):
            score += 2
        if score > 0:
            scored.append((score, -idx, {**entry, "score": score}))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]


_WIN_RESERVED_NAME_RE = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?$", re.IGNORECASE)
_FORBIDDEN_SEGMENT_CHAR_RE = re.compile(r'[<>:"|?*\x7f]')


def _normalize_relpath_key(rel_posix: str) -> str:
    return unicodedata.normalize("NFC", rel_posix).casefold()


def _validate_zip_member_relpath(raw_name: str) -> Path:
    """Validate a ZIP member path against zip-slip, absolute paths, control chars, and cross-platform hazards."""
    if not raw_name or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_name):
        raise AssetPackError(f"PACK_INVALID_PATH: unsafe control/empty member name {raw_name!r}")
    norm = raw_name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise AssetPackError(f"PACK_PATH_ESCAPE: absolute member path not allowed: {raw_name!r}")
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise AssetPackError(f"PACK_PATH_ESCAPE: path traversal segment not allowed: {raw_name!r}")
    for seg in parts:
        if seg.endswith(".") or seg.endswith(" "):
            raise AssetPackError(f"PACK_INVALID_PATH: trailing dot/space not allowed in segment {seg!r}")
        if _FORBIDDEN_SEGMENT_CHAR_RE.search(seg):
            raise AssetPackError(f"PACK_INVALID_PATH: cross-platform forbidden character in segment {seg!r}")
        if _WIN_RESERVED_NAME_RE.match(seg):
            raise AssetPackError(f"PACK_INVALID_PATH: reserved device filename not allowed: {seg!r}")
    return Path(*parts)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(mode)


def import_asset_pack_zip(
    zip_path: Path | str,
    *,
    packs_root: Path | str,
    expected_sha256: Optional[str] = None,
    max_uncompressed_bytes: int = DEFAULT_MAX_PACK_UNCOMPRESSED_BYTES,
    max_files: int = DEFAULT_MAX_PACK_FILES,
    overwrite: bool = False,
) -> ImportedAssetPack:
    """Verify SHA-256 + manifest + zip-slip/bomb guards and atomically install a local asset pack ZIP."""
    if isinstance(max_uncompressed_bytes, bool) or not isinstance(max_uncompressed_bytes, int) or max_uncompressed_bytes <= 0:
        raise ValueError("max_uncompressed_bytes must be a positive integer.")
    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files <= 0:
        raise ValueError("max_files must be a positive integer.")

    zp = Path(zip_path).expanduser().resolve()
    if not zp.exists() or not zp.is_file():
        raise FileNotFoundError(f"Asset pack ZIP not found: {zp}")

    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not _SHA256_RE.match(expected_sha256.strip()):
            raise AssetPackError(f"PACK_INVALID_SHA256: expected_sha256 must be 64 hex chars, got {expected_sha256!r}")

    archive_sha = sha256_file(zp)
    if expected_sha256 is not None and archive_sha.lower() != expected_sha256.strip().lower():
        raise AssetPackError(
            f"PACK_SHA256_MISMATCH: expected {expected_sha256.strip().lower()}, got {archive_sha}."
        )

    dest_root = Path(packs_root).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    try:
        zf_ctx = zipfile.ZipFile(zp, "r")
    except zipfile.BadZipFile as exc:
        raise AssetPackError(f"PACK_CORRUPT_ZIP: {zp} is not a valid ZIP archive.") from exc

    archive_size = zp.stat().st_size
    with zf_ctx as zf:
        infos = zf.infolist()
        for info in infos:
            if not info.filename:
                raise AssetPackError("PACK_INVALID_PATH: empty ZIP member filename.")
        file_infos = [i for i in infos if not i.is_dir()]
        if not file_infos:
            raise AssetPackError("PACK_EMPTY: ZIP archive contains no files.")
        if len(file_infos) > max_files:
            raise AssetPackError(f"PACK_TOO_MANY_FILES: {len(file_infos)} exceeds limit {max_files}.")

        seen_paths: set[str] = set()
        seen_paths_norm: set[str] = set()
        dir_prefixes_norm: set[str] = set()
        declared_total = 0
        for info in infos:
            if _is_zip_symlink(info):
                raise AssetPackError(f"PACK_SYMLINK_FORBIDDEN: symlink entry not allowed: {info.filename!r}")
            rel = _validate_zip_member_relpath(info.filename)
            if info.is_dir():
                continue
            rel_posix = rel.as_posix()
            rel_norm_key = _normalize_relpath_key(rel_posix)
            if rel_norm_key in seen_paths_norm:
                raise AssetPackError(
                    f"PACK_DUPLICATE_ENTRY: duplicate file path (case/unicode-insensitive) {rel_posix!r} in ZIP."
                )
            seen_paths.add(rel_posix)
            seen_paths_norm.add(rel_norm_key)
            parts = rel.parts
            for depth in range(1, len(parts)):
                dir_prefixes_norm.add(_normalize_relpath_key("/".join(parts[:depth])))
            if info.file_size < 0:
                raise AssetPackError(f"PACK_INVALID_SIZE: negative size for {rel_posix!r}")
            declared_total += info.file_size
            if declared_total > max_uncompressed_bytes:
                raise AssetPackError(
                    f"PACK_SIZE_EXCEEDED: uncompressed size exceeds limit ({max_uncompressed_bytes} bytes)."
                )
            if info.compress_size > 0 and (info.file_size / info.compress_size) > DEFAULT_MAX_COMPRESSION_RATIO and info.file_size >= 1024 * 1024:
                raise AssetPackError(
                    f"PACK_ZIP_BOMB: suspicious compression ratio on {rel_posix!r}."
                )
            if rel_norm_key == ".install_receipt.json":
                raise AssetPackError("PACK_RESERVED_FILE: '.install_receipt.json' is reserved.")

        path_conflicts = seen_paths_norm & dir_prefixes_norm
        if path_conflicts:
            raise AssetPackError(
                f"PACK_PATH_CONFLICT: file/directory name collision in ZIP: {sorted(path_conflicts)}"
            )

        if declared_total >= 1024 * 1024 and (declared_total / max(1, archive_size)) > DEFAULT_MAX_COMPRESSION_RATIO:
            raise AssetPackError(
                f"PACK_ZIP_BOMB: aggregate compression ratio exceeds limit ({declared_total}/{archive_size})."
            )

        if "pack.json" not in seen_paths:
            raise AssetPackError("PACK_MANIFEST_MISSING: ZIP archive must contain top-level 'pack.json'.")

        with tempfile.TemporaryDirectory(prefix=".kf_pack_stage_", dir=str(dest_root)) as stage_dir:
            stage_root = Path(stage_dir).resolve()
            actual_total = 0
            extracted_files: Dict[str, Path] = {}
            for info in file_infos:
                rel = _validate_zip_member_relpath(info.filename)
                out_file = (stage_root / rel).resolve()
                if stage_root not in out_file.parents:
                    raise AssetPackError(f"PACK_PATH_ESCAPE: resolved path escapes staging dir: {info.filename!r}")
                out_file.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_stream, out_file.open("wb") as dst_stream:
                    while True:
                        chunk = src_stream.read(65536)
                        if not chunk:
                            break
                        actual_total += len(chunk)
                        if actual_total > max_uncompressed_bytes:
                            raise AssetPackError(
                                f"PACK_SIZE_EXCEEDED: extracted bytes exceeded limit ({max_uncompressed_bytes})."
                            )
                        dst_stream.write(chunk)
                extracted_files[rel.as_posix()] = out_file

            try:
                manifest = json.loads(extracted_files["pack.json"].read_text(encoding="utf-8"))
            except Exception as exc:
                raise AssetPackError(f"PACK_MANIFEST_INVALID: failed to parse pack.json: {exc}") from exc

            if not isinstance(manifest, dict):
                raise AssetPackError("PACK_MANIFEST_INVALID: pack.json root must be an object.")
            pack_id = manifest.get("pack_id")
            version = manifest.get("version")
            kind = manifest.get("kind", "style_profile")
            files_spec = manifest.get("files")

            if (
                not isinstance(pack_id, str)
                or not _PACK_ID_RE.match(pack_id)
                or ".." in pack_id
                or pack_id.endswith(".")
            ):
                raise AssetPackError(f"PACK_MANIFEST_INVALID: invalid pack_id {pack_id!r}")
            if (
                not isinstance(version, str)
                or not version.strip()
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in version)
            ):
                raise AssetPackError(f"PACK_MANIFEST_INVALID: invalid version {version!r}")
            if kind not in ("style_profile", "visual_pack", "sfx_pack"):
                raise AssetPackError(f"PACK_MANIFEST_INVALID: unsupported kind {kind!r}")
            if not isinstance(files_spec, dict) or not files_spec:
                raise AssetPackError("PACK_MANIFEST_INVALID: 'files' must be a non-empty {rel_path: sha256} map.")

            declared_paths: set[str] = set()
            declared_paths_norm: set[str] = set()
            for rel_key, expected_file_sha in files_spec.items():
                rel_norm = _validate_zip_member_relpath(str(rel_key)).as_posix()
                rel_norm_key = _normalize_relpath_key(rel_norm)
                if rel_norm_key in declared_paths_norm:
                    raise AssetPackError(
                        f"PACK_DUPLICATE_ENTRY: duplicate manifest file entry (case/unicode-insensitive) {rel_norm!r}."
                    )
                declared_paths.add(rel_norm)
                declared_paths_norm.add(rel_norm_key)
                if rel_norm not in extracted_files:
                    raise AssetPackError(f"PACK_FILE_MISSING: manifest declares {rel_norm!r} not found in ZIP.")
                if not isinstance(expected_file_sha, str) or not _SHA256_RE.match(expected_file_sha):
                    raise AssetPackError(
                        f"PACK_MANIFEST_INVALID: invalid sha256 for {rel_norm!r}: {expected_file_sha!r}"
                    )
                actual_file_sha = sha256_file(extracted_files[rel_norm])
                if actual_file_sha.lower() != expected_file_sha.lower():
                    raise AssetPackError(
                        f"PACK_FILE_SHA256_MISMATCH: {rel_norm!r} expected {expected_file_sha.lower()}, got {actual_file_sha}."
                    )

            extra_files = sorted(set(extracted_files) - declared_paths - {"pack.json"})
            if extra_files:
                raise AssetPackError(
                    f"PACK_UNLISTED_FILES: archive contains files not declared in pack.json: {extra_files}"
                )

            # Stamp local installation receipt
            receipt = {
                "pack_id": pack_id,
                "version": version.strip(),
                "kind": kind,
                "archive_sha256": archive_sha,
                "file_count": len(extracted_files),
                "total_bytes": actual_total,
            }
            atomic_write_json(stage_root / ".install_receipt.json", receipt)

            raw_target = dest_root / pack_id
            if raw_target.is_symlink():
                raise AssetPackError(
                    f"PACK_SYMLINK_FORBIDDEN: destination path is a symlink: {raw_target}"
                )
            final_dir = raw_target.resolve()
            if dest_root not in final_dir.parents:
                raise AssetPackError(f"PACK_PATH_ESCAPE: install dir escapes packs_root: {final_dir}")
            backup_dir: Optional[Path] = None
            if final_dir.exists():
                if not final_dir.is_dir():
                    raise AssetPackError(
                        f"PACK_DEST_NOT_DIR: destination path exists and is not a directory: {final_dir}"
                    )
                if not overwrite:
                    raise AssetPackError(
                        f"PACK_ALREADY_EXISTS: pack {pack_id!r} already installed at {final_dir}; pass --overwrite to replace."
                    )
                backup_dir = dest_root / f".{pack_id}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                final_dir.rename(backup_dir)
            try:
                shutil.move(str(stage_root), str(final_dir))
            except BaseException:
                if backup_dir is not None and backup_dir.exists():
                    if final_dir.exists() and not final_dir.is_symlink():
                        shutil.rmtree(final_dir, ignore_errors=True)
                    if not final_dir.exists():
                        try:
                            backup_dir.rename(final_dir)
                        except OSError:
                            pass
                raise
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

    return ImportedAssetPack(
        pack_id=pack_id,
        version=version.strip(),
        kind=kind,
        archive_sha256=archive_sha,
        install_dir=final_dir,
        file_count=len(extracted_files),
        total_bytes=actual_total,
    )


def add_assets_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register `knowflow assets` (`import`, `search`) CLI subcommands."""
    p = subparsers.add_parser(
        "assets",
        help="Import verified local style/visual asset packs (.zip) or search the visual registry",
    )
    sub = p.add_subparsers(dest="assets_command")

    p_imp = sub.add_parser("import", help="Verify SHA-256 and import a local asset pack ZIP")
    p_imp.add_argument("--zip", dest="zip_path", required=True, help="Path to local asset pack .zip")
    p_imp.add_argument("--sha256", default=None, help="Optional expected SHA-256 of the ZIP archive")
    p_imp.add_argument(
        "--packs-dir",
        default=str(Path.home() / ".cache" / "knowflow" / "packs"),
        help="Isolated destination directory for verified packs",
    )
    p_imp.add_argument("--overwrite", action="store_true", help="Replace an existing pack with the same pack_id")
    p_imp.add_argument("--json", action="store_true", help="Output JSON result")
    p_imp.set_defaults(func=_cmd_assets_import)

    p_srch = sub.add_parser("search", help="Search the visual primitive & variant registry")
    p_srch.add_argument("query", help="Semantic query (e.g. '数据 趋势', '代码终端', '对比')")
    p_srch.add_argument("--top-k", type=int, default=3, help="Maximum candidates to return (default: 3)")
    p_srch.add_argument("--json", action="store_true", help="Output JSON result")
    p_srch.set_defaults(func=_cmd_assets_search)

    p.set_defaults(func=lambda _a: (p.print_help(), 0)[1])
    return p


def _cmd_assets_import(args: argparse.Namespace) -> int:
    try:
        res = import_asset_pack_zip(
            args.zip_path,
            packs_root=args.packs_dir,
            expected_sha256=args.sha256,
            overwrite=bool(args.overwrite),
        )
    except (AssetPackError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    payload = {
        "ok": True,
        "pack_id": res.pack_id,
        "version": res.version,
        "kind": res.kind,
        "archive_sha256": res.archive_sha256,
        "install_dir": str(res.install_dir),
        "file_count": res.file_count,
        "total_bytes": res.total_bytes,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Imported pack {res.pack_id}@{res.version} ({res.file_count} files) -> {res.install_dir}")
    return 0


def _cmd_assets_search(args: argparse.Namespace) -> int:
    try:
        hits = search_visual_registry(args.query, top_k=args.top_k)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"ok": True, "query": args.query, "results": hits}, ensure_ascii=False, indent=2))
    else:
        for idx, h in enumerate(hits, 1):
            print(f"{idx}. {h['primitive']}/{h['variant']} ({h['label']}) [score={h['score']}]")
    return 0
