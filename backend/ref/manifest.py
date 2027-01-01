"""Platform-agnostic Local Import Manifest (`import_manifest.json`) with incremental checkpoint tracking.

MIT Repository Boundary:
- Defines a neutral schema for locally stored reference materials (transcripts, audio, video).
- Contains ZERO platform-specific URL scraping, cookie handling, or anti-bot bypass semantics.
- Users bear sole copyright and usage-rights responsibility for all locally imported files and
  any optional transmission to external ASR/VLM APIs.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from backend.core.lock import JobLock, JobLockTimeoutError
from backend.core.storage import atomic_write_json, sha256_file

ImportItemKind = Literal["transcript", "audio", "video"]
ImportItemStatus = Literal["pending", "transcribed", "analyzed", "failed", "skipped"]

DEFAULT_USER_RIGHTS_NOTICE = (
    "KnowFlow Studio processes only user-supplied local files. You are solely responsible "
    "for ensuring you hold the necessary copyright, license, or lawful usage rights for all "
    "imported materials and any optional transmission to external ASR/VLM services."
)

TRANSCRIPT_EXTENSIONS = frozenset({".md", ".txt", ".srt", ".vtt"})
AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm"})

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_ITEM_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_LANG_RE = re.compile(r"\A[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*\Z")
_UNSET: Any = object()


class RefManifestError(RuntimeError):
    """Structured error for Local Import Manifest operations."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_macos_system_root_symlink(path: Path) -> bool:
    """Allow standard macOS root OS symlinks (/tmp, /var, /etc -> private/*) during ancestor checks."""
    if str(path) not in ("/tmp", "/var", "/etc"):
        return False
    try:
        target = os.readlink(path)
        return target in ("private/tmp", "private/var", "private/etc", "/private/tmp", "/private/var", "/private/etc")
    except OSError:
        return False


def _check_not_symlink(path: Path, *, label: str) -> None:
    if path.is_symlink():
        raise RefManifestError("REF_SYMLINK_FORBIDDEN", f"Symlink is forbidden for {label}: {path.name}")


def _check_path_and_ancestors_not_symlink(path: Path, *, label: str) -> None:
    """Reject symlinks on `path` or any of its non-OS-root ancestor directories (before `..` collapse)."""
    raw_path = path if path.is_absolute() else (Path.cwd() / path)
    cur = Path(raw_path.anchor) if raw_path.anchor else Path(".")
    for part in raw_path.parts[1:] if raw_path.anchor else raw_path.parts:
        if part == ".":
            continue
        if part == "..":
            cur = cur.parent
            continue
        cur = cur / part
        if cur.is_symlink() and not _is_macos_system_root_symlink(cur):
            raise RefManifestError(
                "REF_SYMLINK_FORBIDDEN",
                f"Symlink is forbidden in {label} path component: {cur.name}",
            )


def _validate_rel_posix_path(rel_path: str, *, field_name: str = "rel_path") -> str:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"{field_name} must be a non-empty relative path.")
    if "\x00" in rel_path or any(ord(c) < 32 or ord(c) == 127 for c in rel_path):
        raise ValueError(f"{field_name} contains illegal control characters.")
    if "\\" in rel_path:
        raise ValueError(f"{field_name} must use POSIX forward slashes, got {rel_path!r}.")
    if rel_path.startswith("/") or re.match(r"^[A-Za-z]:", rel_path):
        raise ValueError(f"{field_name} must be relative, not absolute: {rel_path!r}.")
    parts = rel_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"{field_name} must be a normalized relative path without '.' or '..': {rel_path!r}.")
    return rel_path


def _resolve_contained_file(root_dir: Path, rel_path: str, *, label: str) -> Path:
    """Resolve `root_dir / rel_path`, rejecting symlinks along any component and path escapes."""
    try:
        clean_rel = _validate_rel_posix_path(rel_path, field_name=label)
    except ValueError as exc:
        raise RefManifestError("REF_INVALID_PATH", str(exc)) from exc

    cur = root_dir
    for part in clean_rel.split("/"):
        cur = cur / part
        _check_not_symlink(cur, label=f"{label} ({clean_rel})")

    root_resolved = root_dir.resolve()
    target_resolved = cur.resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise RefManifestError(
            "REF_PATH_ESCAPE",
            f"{label} escapes root directory: {clean_rel!r}",
        ) from exc
    return cur


def classify_media_kind(path: Path) -> Optional[ImportItemKind]:
    """Classify a local file by extension into transcript/audio/video, or None if unsupported."""
    ext = path.suffix.lower()
    if ext in TRANSCRIPT_EXTENSIONS:
        return "transcript"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    return None


def make_deterministic_item_id(rel_path: str) -> str:
    """Generate a stable, collision-resistant ASCII item_id from normalized relative path."""
    digest = hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(rel_path).stem).strip("._-")
    prefix = (stem[:32] if stem else "item")
    if not prefix[0].isalnum():
        prefix = f"item_{prefix}"
    return f"{prefix}_{digest}"


class LocalImportItem(BaseModel):
    """Single locally imported reference asset tracked in `import_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1, max_length=128)
    rel_path: str = Field(..., min_length=1)
    kind: ImportItemKind
    title: Optional[str] = None
    sha256: str = Field(..., min_length=64, max_length=64)
    size_bytes: int = Field(..., ge=0)
    duration_ms: Optional[int] = Field(default=None, ge=0)
    language: str = Field(default="zh", min_length=1, max_length=32)
    status: ImportItemStatus = "pending"
    transcript_path: Optional[str] = None
    analysis_path: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    imported_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
    tags: List[str] = Field(default_factory=list)

    @field_validator("item_id")
    @classmethod
    def _check_item_id(cls, v: str) -> str:
        if not _ITEM_ID_RE.match(v):
            raise ValueError(f"Invalid item_id {v!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$")
        return v

    @field_validator("rel_path")
    @classmethod
    def _check_rel_path(cls, v: str) -> str:
        return _validate_rel_posix_path(v, field_name="rel_path")

    @field_validator("transcript_path", "analysis_path")
    @classmethod
    def _check_optional_rel_path(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _validate_rel_posix_path(v, field_name="artifact_path")

    @field_validator("language")
    @classmethod
    def _check_language(cls, v: str) -> str:
        if not isinstance(v, str) or not _LANG_RE.match(v):
            raise ValueError(f"Invalid language tag {v!r}: expected BCP-47 like 'zh' or 'en-US'.")
        return v

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, v: str) -> str:
        if not _SHA256_RE.match(v):
            raise ValueError("sha256 must be a 64-char lowercase hex digest.")
        return v


class LocalImportManifest(BaseModel):
    """Neutral local import manifest (`import_manifest.json`) for `knowflow ref`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    manifest_id: str = Field(..., min_length=1, max_length=128)
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
    user_rights_notice: str = Field(default=DEFAULT_USER_RIGHTS_NOTICE, min_length=10)
    items: List[LocalImportItem] = Field(default_factory=list)

    @field_validator("manifest_id")
    @classmethod
    def _check_manifest_id(cls, v: str) -> str:
        if not isinstance(v, str) or not _ITEM_ID_RE.match(v):
            raise ValueError(f"Invalid manifest_id {v!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$")
        return v

    @field_validator("items")
    @classmethod
    def _check_unique_items(cls, items: List[LocalImportItem]) -> List[LocalImportItem]:
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()
        for it in items:
            if it.item_id in seen_ids:
                raise ValueError(f"Duplicate item_id in import_manifest.json: {it.item_id!r}")
            if it.rel_path in seen_paths:
                raise ValueError(f"Duplicate rel_path in import_manifest.json: {it.rel_path!r}")
            seen_ids.add(it.item_id)
            seen_paths.add(it.rel_path)
        return items

    def status_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {
            "pending": 0,
            "transcribed": 0,
            "analyzed": 0,
            "failed": 0,
            "skipped": 0,
        }
        for it in self.items:
            counts[it.status] = counts.get(it.status, 0) + 1
        return counts


@dataclass(frozen=True)
class ManifestScanResult:
    """Summary returned by `scan_and_update_manifest`."""

    manifest_path: Path
    manifest: LocalImportManifest
    added_ids: List[str] = field(default_factory=list)
    updated_ids: List[str] = field(default_factory=list)
    unchanged_ids: List[str] = field(default_factory=list)
    missing_rel_paths: List[str] = field(default_factory=list)
    pruned_ids: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def load_import_manifest(manifest_path: Path | str) -> LocalImportManifest:
    """Load and validate an existing `import_manifest.json`, rejecting symlinks and corrupt JSON."""
    mp = Path(manifest_path)
    _check_path_and_ancestors_not_symlink(mp, label="import_manifest.json")
    if not mp.is_file():
        raise RefManifestError("REF_MANIFEST_NOT_FOUND", f"Import manifest not found: {mp}")
    try:
        raw = mp.read_text(encoding="utf-8")
        return LocalImportManifest.model_validate_json(raw)
    except (ValidationError, ValueError, OSError) as exc:
        raise RefManifestError(
            "REF_MANIFEST_INVALID",
            f"Invalid or corrupt import_manifest.json: {exc}",
        ) from exc


def _discover_local_files(
    source_dir: Path,
    *,
    ignore_names: Sequence[str] = ("import_manifest.json",),
    max_files: int = 5000,
) -> List[Tuple[str, Path, ImportItemKind]]:
    """Deterministically walk `source_dir` without following symlinks; fail-closed on symlinked media."""
    discovered: List[Tuple[str, Path, ImportItemKind]] = []
    ignore_set = set(ignore_names)

    def _walk(cur_dir: Path, rel_prefix: str) -> None:
        try:
            entries = sorted(os.scandir(cur_dir), key=lambda e: e.name)
        except OSError as exc:
            raise RefManifestError("REF_SCAN_IO_ERROR", f"Cannot read directory {cur_dir}: {exc}") from exc
        for entry in entries:
            name = entry.name
            if name.startswith("."):
                continue
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            entry_path = cur_dir / name
            if entry.is_symlink():
                raise RefManifestError(
                    "REF_SYMLINK_FORBIDDEN",
                    f"Symlink is forbidden inside import directory: {rel}",
                )
            if entry.is_dir(follow_symlinks=False):
                _walk(entry_path, rel)
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            if rel in ignore_set or name in ignore_set:
                continue
            kind = classify_media_kind(entry_path)
            if kind is None:
                continue
            if len(discovered) >= max_files:
                raise RefManifestError(
                    "REF_TOO_MANY_FILES",
                    f"Import directory exceeds maximum supported file count ({max_files}).",
                )
            discovered.append((rel, entry_path, kind))

    _walk(source_dir, "")
    return discovered


def scan_and_update_manifest(
    source_dir: Path | str,
    *,
    manifest_path: Optional[Path | str] = None,
    manifest_id: Optional[str] = None,
    language: str = "zh",
    prune_missing: bool = False,
    lock_timeout: float = 10.0,
) -> ManifestScanResult:
    """Incrementally scan `source_dir` and update `import_manifest.json` with checkpoint preservation.

    - Unchanged files (`rel_path` + `sha256` match) keep their existing `status` and artifact pointers.
    - Modified files (`sha256` changed) reset to `status="pending"` and clear stale errors.
    - New files are added with `status="pending"`.
    - Files missing on disk are reported in `missing_rel_paths` (and removed if `prune_missing=True`).
    """
    if not isinstance(language, str) or not _LANG_RE.match(language.strip()) or language != language.strip():
        raise RefManifestError("REF_INVALID_ARGUMENT", f"Invalid language tag {language!r}: expected BCP-47 like 'zh' or 'en-US'.")
    if manifest_id is not None:
        if not isinstance(manifest_id, str) or not _ITEM_ID_RE.match(manifest_id):
            raise RefManifestError("REF_INVALID_ARGUMENT", f"Invalid manifest_id {manifest_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$")

    root = Path(source_dir)
    _check_path_and_ancestors_not_symlink(root, label="source_dir")
    if not root.exists() or not root.is_dir():
        raise RefManifestError("REF_SOURCE_DIR_MISSING", f"Import directory does not exist: {root}")

    mp = Path(manifest_path) if manifest_path is not None else (root / "import_manifest.json")
    _check_path_and_ancestors_not_symlink(mp, label="import_manifest.json")
    try:
        mp.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RefManifestError("REF_MANIFEST_IO_ERROR", f"Cannot create manifest parent directory: {exc}") from exc
    _check_path_and_ancestors_not_symlink(mp, label="import_manifest.json")

    lock = JobLock(mp.parent / ".knowflow_ref.lock", timeout=lock_timeout)
    try:
        with lock:
            now = _utc_now_iso()
            existing: Optional[LocalImportManifest] = None
            if mp.exists():
                existing = load_import_manifest(mp)

            prev_by_rel: Dict[str, LocalImportItem] = (
                {it.rel_path: it for it in existing.items} if existing is not None else {}
            )

            ignore_names = [mp.name] if mp.parent.resolve() == root.resolve() else []
            discovered = _discover_local_files(root, ignore_names=ignore_names)

            seen_rels: set[str] = set()
            new_items: List[LocalImportItem] = []
            added_ids: List[str] = []
            updated_ids: List[str] = []
            unchanged_ids: List[str] = []
            warnings: List[str] = []

            for rel, full_path, kind in discovered:
                _resolve_contained_file(root, rel, label="import item")
                digest = sha256_file(full_path)
                size_bytes = full_path.stat().st_size
                seen_rels.add(rel)

                prev = prev_by_rel.get(rel)
                if prev is not None and prev.sha256 == digest and prev.kind == kind:
                    new_items.append(prev)
                    unchanged_ids.append(prev.item_id)
                elif prev is not None:
                    # Content changed: invalidate checkpoint and reset to pending
                    updated_item = prev.model_copy(
                        update={
                            "kind": kind,
                            "sha256": digest,
                            "size_bytes": size_bytes,
                            "status": "pending",
                            "duration_ms": None,
                            "transcript_path": None,
                            "analysis_path": None,
                            "error_code": None,
                            "error_message": None,
                            "updated_at": now,
                        }
                    )
                    new_items.append(updated_item)
                    updated_ids.append(updated_item.item_id)
                else:
                    item_id = make_deterministic_item_id(rel)
                    new_item = LocalImportItem(
                        item_id=item_id,
                        rel_path=rel,
                        kind=kind,
                        title=full_path.stem,
                        sha256=digest,
                        size_bytes=size_bytes,
                        language=language,
                        status="pending",
                        imported_at=now,
                        updated_at=now,
                    )
                    new_items.append(new_item)
                    added_ids.append(item_id)

            missing_rel_paths: List[str] = []
            pruned_ids: List[str] = []
            for rel, prev in prev_by_rel.items():
                if rel not in seen_rels:
                    missing_rel_paths.append(rel)
                    if prune_missing:
                        pruned_ids.append(prev.item_id)
                    else:
                        new_items.append(prev)
                        warnings.append(
                            f"REF_ITEM_MISSING_ON_DISK: {rel} ({prev.item_id}) not found on disk; "
                            "kept in manifest (pass --prune-missing to remove)."
                        )

            new_items.sort(key=lambda it: it.rel_path)

            try:
                manifest = LocalImportManifest(
                    schema_version="1.0",
                    manifest_id=(
                        existing.manifest_id
                        if existing is not None
                        else (
                            manifest_id
                            if manifest_id is not None
                            else f"ref_{hashlib.sha256(str(root.resolve()).encode('utf-8')).hexdigest()[:12]}"
                        )
                    ),
                    created_at=existing.created_at if existing is not None else now,
                    updated_at=now,
                    user_rights_notice=(
                        existing.user_rights_notice if existing is not None else DEFAULT_USER_RIGHTS_NOTICE
                    ),
                    items=new_items,
                )
            except ValidationError as exc:
                raise RefManifestError("REF_MANIFEST_INVALID", f"Invalid manifest parameters: {exc}") from exc
            atomic_write_json(mp, manifest.model_dump(mode="json"))

            return ManifestScanResult(
                manifest_path=mp,
                manifest=manifest,
                added_ids=added_ids,
                updated_ids=updated_ids,
                unchanged_ids=unchanged_ids,
                missing_rel_paths=sorted(missing_rel_paths),
                pruned_ids=pruned_ids,
                warnings=warnings,
            )
    except JobLockTimeoutError as exc:
        raise RefManifestError("REF_LOCK_TIMEOUT", str(exc)) from exc


def mark_item_status(
    manifest_path: Path | str,
    item_id: str,
    *,
    status: ImportItemStatus,
    transcript_path: Any = _UNSET,
    analysis_path: Any = _UNSET,
    duration_ms: Any = _UNSET,
    error_code: Optional[str] = None,
    error_message: Optional[str] = None,
    lock_timeout: float = 10.0,
) -> LocalImportManifest:
    """Atomically update a single item's checkpoint status in `import_manifest.json`."""
    mp = Path(manifest_path)
    _check_path_and_ancestors_not_symlink(mp, label="import_manifest.json")
    if not mp.is_file():
        raise RefManifestError("REF_MANIFEST_NOT_FOUND", f"Import manifest not found: {mp}")

    lock = JobLock(mp.parent / ".knowflow_ref.lock", timeout=lock_timeout)
    try:
        with lock:
            manifest = load_import_manifest(mp)
            now = _utc_now_iso()
            found = False
            updated_items: List[LocalImportItem] = []
            for it in manifest.items:
                if it.item_id == item_id:
                    found = True
                    upd = {
                        "status": status,
                        "updated_at": now,
                        "error_code": error_code if status == "failed" else None,
                        "error_message": error_message if status == "failed" else None,
                    }
                    if transcript_path is not _UNSET:
                        upd["transcript_path"] = transcript_path
                    if analysis_path is not _UNSET:
                        upd["analysis_path"] = analysis_path
                    if duration_ms is not _UNSET:
                        if duration_ms is not None and (isinstance(duration_ms, bool) or not isinstance(duration_ms, int)):
                            raise RefManifestError(
                                "REF_ITEM_UPDATE_INVALID",
                                f"duration_ms must be a non-negative int or None (not bool/str), got {duration_ms!r}",
                            )
                        upd["duration_ms"] = duration_ms
                    try:
                        candidate = it.model_dump()
                        candidate.update(upd)
                        validated_item = LocalImportItem.model_validate(candidate)
                        updated_items.append(validated_item)
                    except ValidationError as exc:
                        raise RefManifestError("REF_ITEM_UPDATE_INVALID", str(exc)) from exc
                else:
                    updated_items.append(it)
            if not found:
                raise RefManifestError("REF_ITEM_NOT_FOUND", f"Item {item_id!r} not found in {mp.name}")

            updated_manifest = manifest.model_copy(update={"items": updated_items, "updated_at": now})
            atomic_write_json(mp, updated_manifest.model_dump(mode="json"))
            return updated_manifest
    except JobLockTimeoutError as exc:
        raise RefManifestError("REF_LOCK_TIMEOUT", str(exc)) from exc
