"""Atomic file persistence and deterministic hashing utilities (FS-SSOT)."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Any


def _fsync_directory(directory: Path) -> None:
    """Best-effort fsync on parent directory on POSIX so os.replace is durable."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(directory), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(target: Path | str, data: bytes) -> Path:
    """Atomically write bytes via `.tmp.<pid>.<rand> -> flush -> fsync -> os.replace`."""
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target_path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    tmp_path = target_path.parent / tmp_name
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        _fsync_directory(target_path.parent)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target_path


def atomic_write_text(target: Path | str, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to disk."""
    return atomic_write_bytes(target, text.encode(encoding))


def atomic_write_json(target: Path | str, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write strict RFC 8259 JSON (UTF-8, allow_nan=False, trailing newline)."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"
    return atomic_write_text(target, serialized, encoding="utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str, *, encoding: str = "utf-8") -> str:
    """Return lowercase hex SHA-256 digest of text."""
    return sha256_bytes(text.encode(encoding))


def sha256_file(path: Path | str, *, chunk_size: int = 65536) -> str:
    """Stream-hash a file on disk without loading it entirely into RAM."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hash over strict canonical sorted-key JSON."""
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return sha256_bytes(raw)


def list_jobs(
    jobs_root: Path | str,
    *,
    include_corrupt: bool = False,
) -> list[dict[str, Any]]:
    """Direct FS-SSOT scan of `jobs/*/job.json` (zero SQLite dependency), sorted by `updated_at` desc."""
    root = Path(jobs_root).expanduser()
    if not root.exists() or not root.is_dir():
        return []

    records: list[tuple[str, float, dict[str, Any]]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        job_file = child / "job.json"
        if not job_file.is_file():
            continue
        try:
            mtime = job_file.stat().st_mtime
            data = json.loads(job_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("job.json root is not a JSON object")
            entry = dict(data)
            entry.setdefault("job_id", child.name)
            entry["_job_dir"] = str(child)
            sort_ts = str(entry.get("updated_at") or entry.get("created_at") or "")
            records.append((sort_ts, mtime, entry))
        except Exception as exc:
            if include_corrupt:
                records.append(
                    (
                        "",
                        0.0,
                        {
                            "job_id": child.name,
                            "_job_dir": str(child),
                            "_corrupt": True,
                            "_error": str(exc),
                        },
                    )
                )

    records.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in records]
