"""Thin local-only HTTP API & static asset server for the KnowFlow Studio 1-page console (M3-3).

Zero extra dependencies (pure Python stdlib `http.server.ThreadingHTTPServer`).
Strictly binds to loopback (`127.0.0.1` / `localhost` / `::1`) and exposes only:
- `GET /api/health`
- `GET /api/jobs`
- `GET /api/manifests`
- `GET /api/jobs/<job_id>/detail`
- `GET /api/jobs/<job_id>/logs`
- `GET /api/jobs/<job_id>/video` (supports HTTP 206 Range seeking)
- `POST /api/jobs/<job_id>/retake` (spawns `knowflow retake` with `shell=False`)
"""

from __future__ import annotations

import argparse
import collections
import json
import mimetypes
import os
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

from backend import __version__
from backend.core.security import build_default_scrubber

_SCRUBBER = build_default_scrubber()


def scrub_text(text: str) -> str:
    return _SCRUBBER.scrub_text(text)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_FRONTEND_DIST: Path = REPO_ROOT / "frontend" / "dist"
DEFAULT_FALLBACK_HTML: Path = Path(__file__).resolve().with_name("console_fallback.html")

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_JOB_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_CHAPTER_ID_RE = re.compile(r"\Ach[0-9]{2,4}\Z")
_RANGE_RE = re.compile(r"\Abytes=(\d*)-(\d*)\Z")
_MAX_BODY_BYTES = 16 * 1024
_MAX_LOG_LINES = 500

_MACOS_SYSTEM_ROOT_SYMLINKS: Dict[str, Tuple[str, ...]] = {
    "/tmp": ("private/tmp", "/private/tmp"),
    "/var": ("private/var", "/private/var"),
    "/etc": ("private/etc", "/private/etc"),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_macos_system_root_symlink(path: Path) -> bool:
    if sys.platform != "darwin":
        return False
    allowed = _MACOS_SYSTEM_ROOT_SYMLINKS.get(str(path))
    if not allowed:
        return False
    try:
        return os.readlink(path) in allowed
    except OSError:
        return False


def _has_user_symlink(path: Path) -> bool:
    """Return True if `path` or any ancestor is a user-created symlink or Windows junction."""
    raw_path = path if path.is_absolute() else (Path.cwd() / path)
    anchor = raw_path.anchor
    if os.name == "posix" and anchor == "//":
        anchor = "/"
    cur = Path(anchor) if anchor else Path(".")
    parts = raw_path.parts[1:] if raw_path.anchor else raw_path.parts
    for part in parts:
        if part == ".":
            continue
        if part == "..":
            cur = cur.parent
            continue
        cur = cur / part
        try:
            is_sym = cur.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(cur))
        except OSError:
            return True
        if is_sym and not _is_macos_system_root_symlink(cur):
            return True
    return False


def _is_loopback_origin(origin: str) -> bool:
    """Allow only strict loopback Origin headers (no userinfo, path, query, or fragment)."""
    try:
        parsed = urlparse(origin.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        return False
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file() or _has_user_symlink(path):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _extract_chapters(job_dir: Path) -> List[Dict[str, Any]]:
    """Extract chapter metadata from compiled script/storyboard or raw script."""
    compiled = _safe_read_json(job_dir / "02_script_compiled.json")
    if compiled and isinstance(compiled.get("chapters"), list):
        out: List[Dict[str, Any]] = []
        for ch in compiled["chapters"]:
            if not isinstance(ch, dict):
                continue
            cid = str(ch.get("chapter_id") or "").strip()
            if not _CHAPTER_ID_RE.match(cid):
                continue
            beats = ch.get("beats") if isinstance(ch.get("beats"), list) else []
            beat_count = len(beats) if beats else int(ch.get("beat_count") or 0)
            est_ms = int(ch.get("est_total_dur_ms") or 0)
            out.append(
                {
                    "chapter_id": cid,
                    "title": str(ch.get("title") or cid),
                    "beat_count": beat_count,
                    "est_dur_s": round(est_ms / 1000.0, 1) if est_ms > 0 else None,
                }
            )
        if out:
            return out

    # Fallback: parse `## [ch01]` headers from 02_script.md
    script_md = job_dir / "02_script.md"
    if script_md.is_file() and not _has_user_symlink(script_md):
        try:
            text = script_md.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            text = ""
        matches = re.findall(r"^##\s+\[(ch\d{2,4})\]\s*(.*)$", text, flags=re.MULTILINE)
        if matches:
            return [
                {
                    "chapter_id": cid,
                    "title": title.strip() or cid,
                    "beat_count": 0,
                    "est_dur_s": None,
                }
                for cid, title in matches
            ]
    return []


def _summarize_job(job_id: str, job_dir: Path, *, readonly_example: bool) -> Dict[str, Any]:
    qa = _safe_read_json(job_dir / "qa_report.json")
    export_manifest = _safe_read_json(job_dir / "06_export_manifest.json")
    chapters = _extract_chapters(job_dir)
    final_mp4 = job_dir / "final.mp4"
    has_video = final_mp4.is_file() and not _has_user_symlink(final_mp4)

    stages = {
        "s2_script": (job_dir / "02_script_compiled.json").is_file() or (job_dir / "02_script.md").is_file(),
        "s3_storyboard": (job_dir / "03_storyboard_compiled.json").is_file() or (job_dir / "03_storyboard.yaml").is_file(),
        "s4_voice": (job_dir / "04_voice_manifest.json").is_file() or (job_dir / "audio").is_dir(),
        "s5_align": (job_dir / "05_timeline.json").is_file() or (job_dir / "captions.srt").is_file(),
        "s6_export": has_video and qa is not None,
    }

    checks = qa.get("checks", []) if isinstance(qa, dict) and isinstance(qa.get("checks"), list) else []
    qa_counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for chk in checks:
        if isinstance(chk, dict):
            st = str(chk.get("status") or "").upper()
            if st in qa_counts:
                qa_counts[st] += 1

    dur_ms = 0
    if isinstance(export_manifest, dict):
        dur_ms = int(export_manifest.get("video_duration_ms") or export_manifest.get("audio_duration_ms") or 0)

    try:
        mtime = datetime.fromtimestamp(job_dir.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        mtime = _utc_now_iso()

    return {
        "job_id": job_id,
        "readonly_example": readonly_example,
        "has_video": has_video,
        "qa_passed": qa.get("passed") if isinstance(qa, dict) else None,
        "qa_counts": qa_counts,
        "duration_s": round(dur_ms / 1000.0, 1) if dur_ms > 0 else None,
        "chapter_count": len(chapters),
        "chapters": chapters,
        "stages": stages,
        "updated_at": mtime,
        "video_url": f"/api/jobs/{job_id}/video" if has_video else None,
    }


def _discover_manifests(roots: List[Path]) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir() or _has_user_symlink(root):
            continue
        for cand in sorted(root.rglob("import_manifest.json")):
            if len(results) >= 32:
                break
            if _has_user_symlink(cand):
                continue
            try:
                resolved = cand.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            data = _safe_read_json(cand)
            if not data:
                continue
            items = data.get("items") if isinstance(data.get("items"), list) else []
            counts = {"pending": 0, "transcribed": 0, "analyzed": 0, "failed": 0}
            for item in items:
                if isinstance(item, dict):
                    st = str(item.get("status") or "pending").lower()
                    if st in counts:
                        counts[st] += 1
                    else:
                        counts["pending"] += 1
            results.append(
                {
                    "manifest_id": str(data.get("manifest_id") or cand.parent.name),
                    "rel_path": scrub_text(str(cand.relative_to(root) if root in cand.parents else cand.name)),
                    "source_label": str(data.get("source_label") or "local_import"),
                    "item_count": len(items),
                    "status_counts": counts,
                    "updated_at": str(data.get("updated_at") or _utc_now_iso()),
                }
            )
    return results


class ConsoleState:
    """Thread-safe state holding job registry, active retake process, and scrubbed log ring buffers."""

    def __init__(
        self,
        *,
        jobs_root: Path,
        refs_root: Optional[Path] = None,
        examples_root: Optional[Path] = None,
        frontend_dist: Optional[Path] = None,
        python_exe: Optional[str] = None,
    ) -> None:
        self.jobs_root = jobs_root
        self.refs_root = refs_root or (REPO_ROOT / "refs")
        self.examples_root = examples_root if examples_root is not None else (REPO_ROOT / "examples")
        self.frontend_dist = frontend_dist if frontend_dist is not None else DEFAULT_FRONTEND_DIST
        self.python_exe = python_exe or sys.executable
        self._lock = threading.Lock()
        self._active_task: Optional[Dict[str, Any]] = None
        self._logs: Dict[str, Deque[Dict[str, Any]]] = {}
        self._task_meta: Dict[str, Dict[str, Any]] = {}

    def resolve_job_dir(self, job_id: str) -> Tuple[Optional[Path], bool]:
        """Resolve `job_id` strictly within jobs_root or built-in examples/first_3min_video."""
        if not _JOB_ID_RE.match(job_id):
            return None, False

        # 1. User writable jobs directory
        if self.jobs_root.is_dir() and not _has_user_symlink(self.jobs_root):
            cand = self.jobs_root / job_id
            if cand.is_dir() and not _has_user_symlink(cand):
                try:
                    cand.resolve().relative_to(self.jobs_root.resolve())
                    return cand, False
                except ValueError:
                    return None, False

        # 2. Built-in read-only showcase (`examples/first_3min_video`)
        if job_id == "first_3min_video" and self.examples_root.is_dir():
            ex = self.examples_root / "first_3min_video"
            if ex.is_dir() and not _has_user_symlink(ex):
                return ex, True

        return None, False

    def list_jobs(self) -> List[Dict[str, Any]]:
        jobs: List[Dict[str, Any]] = []
        seen: set[str] = set()

        if self.jobs_root.is_dir() and not _has_user_symlink(self.jobs_root):
            for child in sorted(self.jobs_root.iterdir()):
                if not child.is_dir() or not _JOB_ID_RE.match(child.name) or _has_user_symlink(child):
                    continue
                seen.add(child.name)
                jobs.append(_summarize_job(child.name, child, readonly_example=False))

        if "first_3min_video" not in seen and self.examples_root.is_dir():
            ex = self.examples_root / "first_3min_video"
            if ex.is_dir() and not _has_user_symlink(ex):
                jobs.append(_summarize_job("first_3min_video", ex, readonly_example=True))

        return jobs

    def list_manifests(self) -> List[Dict[str, Any]]:
        roots = [self.refs_root, self.jobs_root]
        return _discover_manifests(roots)

    def get_job_detail(self, job_id: str) -> Optional[Dict[str, Any]]:
        job_dir, readonly = self.resolve_job_dir(job_id)
        if job_dir is None:
            return None
        summary = _summarize_job(job_id, job_dir, readonly_example=readonly)
        qa = _safe_read_json(job_dir / "qa_report.json")
        export_manifest = _safe_read_json(job_dir / "06_export_manifest.json")
        return {
            **summary,
            "qa_report": qa,
            "export_manifest": export_manifest,
        }

    def _append_log(self, job_id: str, level: str, text: str) -> None:
        clean = scrub_text(text.rstrip("\r\n"))
        if not clean:
            return
        with self._lock:
            buf = self._logs.setdefault(job_id, collections.deque(maxlen=_MAX_LOG_LINES))
            buf.append({"ts": _utc_now_iso(), "level": level, "message": clean})

    def get_logs(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            lines = list(self._logs.get(job_id, ()))
            meta = dict(self._task_meta.get(job_id, {"status": "idle", "chapter": None, "exit_code": None, "error_code": None}))
            active = dict(self._active_task) if self._active_task else None
        return {
            "ok": True,
            "job_id": job_id,
            "task": meta,
            "active_task": active,
            "lines": lines,
        }

    def start_retake(
        self,
        job_id: str,
        *,
        chapter: str,
        sync_storyboard: bool = False,
        allow_fast_beat: bool = False,
        force: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        if not _CHAPTER_ID_RE.match(chapter):
            return 400, {
                "ok": False,
                "error_code": "INVALID_CHAPTER_ID",
                "message": f"Invalid chapter id {chapter!r}; expected format like 'ch01'.",
            }

        job_dir, readonly = self.resolve_job_dir(job_id)
        if job_dir is None:
            return 404, {"ok": False, "error_code": "JOB_NOT_FOUND", "message": f"Job not found: {job_id}"}
        if readonly:
            return 400, {
                "ok": False,
                "error_code": "READONLY_EXAMPLE",
                "message": "Built-in example `first_3min_video` is read-only. Copy it into ./jobs/ to run chapter retake.",
            }

        argv: List[str] = [
            self.python_exe,
            "-m",
            "backend.cli.main",
            "retake",
            f"--job-dir={job_dir}",
            f"--chapter={chapter}",
            "--json",
        ]
        if sync_storyboard:
            argv.append("--sync-storyboard")
        if allow_fast_beat:
            argv.append("--allow-fast-beat")
        if force:
            argv.append("--force")

        with self._lock:
            if self._active_task is not None and self._active_task.get("status") == "running":
                return 409, {
                    "ok": False,
                    "error_code": "TASK_ALREADY_RUNNING",
                    "message": f"Another task is already running ({self._active_task.get('job_id')}/{self._active_task.get('chapter')}).",
                }
            started_at = _utc_now_iso()
            meta = {
                "status": "running",
                "job_id": job_id,
                "chapter": chapter,
                "started_at": started_at,
                "finished_at": None,
                "exit_code": None,
                "error_code": None,
            }
            self._active_task = meta
            self._task_meta[job_id] = dict(meta)
            self._logs[job_id] = collections.deque(maxlen=_MAX_LOG_LINES)

        self._append_log(job_id, "INFO", f"Starting chapter retake: {job_id} ({chapter})")

        def _worker() -> None:
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            existing_pp = env.get("PYTHONPATH", "")
            repo_str = str(REPO_ROOT)
            env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str

            rc = 1
            err_code: Optional[str] = None
            stdout_chunks: List[str] = []
            try:
                with subprocess.Popen(
                    argv,
                    shell=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=str(REPO_ROOT),
                    env=env,
                ) as proc:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        stdout_chunks.append(line)
                        lvl = "WARN" if "WARN" in line else ("ERROR" if "ERROR" in line else "INFO")
                        self._append_log(job_id, lvl, line)
                    rc = proc.wait()
            except OSError as exc:
                err_code = "CLI_LAUNCH_ERROR"
                self._append_log(job_id, "ERROR", f"Failed to launch retake CLI: {exc}")

            joined = "".join(stdout_chunks).strip()
            if rc != 0 and not err_code:
                # Try extracting structured error_code from CLI JSON output
                brace = joined.rfind("{")
                if brace != -1:
                    try:
                        parsed = json.loads(joined[brace:])
                        if isinstance(parsed, dict) and isinstance(parsed.get("error_code"), str):
                            err_code = parsed["error_code"]
                    except ValueError:
                        pass
                err_code = err_code or "CLI_EXECUTION_ERROR"

            status = "succeeded" if rc == 0 else "failed"
            self._append_log(
                job_id,
                "PASS" if rc == 0 else "ERROR",
                f"Chapter retake {status} (exit_code={rc}" + (f", error_code={err_code})" if err_code else ")"),
            )
            with self._lock:
                finished = _utc_now_iso()
                final_meta = {
                    "status": status,
                    "job_id": job_id,
                    "chapter": chapter,
                    "started_at": started_at,
                    "finished_at": finished,
                    "exit_code": rc,
                    "error_code": err_code,
                }
                self._task_meta[job_id] = final_meta
                if self._active_task is meta:
                    self._active_task = None

        t = threading.Thread(target=_worker, name=f"retake-{job_id}-{chapter}", daemon=True)
        t.start()
        return 202, {
            "ok": True,
            "status": "running",
            "job_id": job_id,
            "chapter": chapter,
        }


def _make_handler(state: ConsoleState) -> type[BaseHTTPRequestHandler]:
    class ConsoleRequestHandler(BaseHTTPRequestHandler):
        server_version = f"KnowFlowConsole/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence default stderr request spam
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            origin = self.headers.get("Origin")
            if origin and _is_loopback_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            origin = self.headers.get("Origin")
            if origin and not _is_loopback_origin(origin):
                self._send_json(403, {"ok": False, "error_code": "FORBIDDEN_ORIGIN", "message": "Non-loopback Origin rejected."})
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Vary", "Origin")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/health":
                with state._lock:
                    active = dict(state._active_task) if state._active_task else None
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "version": __version__,
                        "active_task": active,
                    },
                )
                return

            if path == "/api/jobs":
                self._send_json(200, {"ok": True, "jobs": state.list_jobs()})
                return

            if path == "/api/manifests":
                self._send_json(200, {"ok": True, "manifests": state.list_manifests()})
                return

            # /api/jobs/<job_id>/<subresource>
            m = re.match(r"\A/api/jobs/([^/]+)/(detail|logs|video)\Z", path)
            if m:
                job_id, sub = m.group(1), m.group(2)
                if not _JOB_ID_RE.match(job_id):
                    self._send_json(400, {"ok": False, "error_code": "INVALID_JOB_ID", "message": "Invalid job_id."})
                    return
                if sub == "detail":
                    detail = state.get_job_detail(job_id)
                    if detail is None:
                        self._send_json(404, {"ok": False, "error_code": "JOB_NOT_FOUND", "message": f"Job not found: {job_id}"})
                    else:
                        self._send_json(200, {"ok": True, "job": detail})
                    return
                if sub == "logs":
                    job_dir, _ = state.resolve_job_dir(job_id)
                    if job_dir is None:
                        self._send_json(404, {"ok": False, "error_code": "JOB_NOT_FOUND", "message": f"Job not found: {job_id}"})
                    else:
                        self._send_json(200, state.get_logs(job_id))
                    return
                if sub == "video":
                    self._serve_video(job_id)
                    return

            if path.startswith("/api/"):
                self._send_json(404, {"ok": False, "error_code": "NOT_FOUND", "message": f"Unknown API endpoint: {path}"})
                return

            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            origin = self.headers.get("Origin")
            if origin is not None and not _is_loopback_origin(origin):
                self._send_json(403, {"ok": False, "error_code": "FORBIDDEN_ORIGIN", "message": "Cross-origin POST rejected."})
                return

            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            m = re.match(r"\A/api/jobs/([^/]+)/retake\Z", path)
            if not m:
                self._send_json(404, {"ok": False, "error_code": "NOT_FOUND", "message": f"Unknown POST endpoint: {path}"})
                return
            job_id = m.group(1)

            try:
                content_len = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"ok": False, "error_code": "INVALID_BODY", "message": "Invalid Content-Length."})
                return
            if content_len < 0 or content_len > _MAX_BODY_BYTES:
                self._send_json(413, {"ok": False, "error_code": "PAYLOAD_TOO_LARGE", "message": "Request body too large."})
                return

            raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._send_json(400, {"ok": False, "error_code": "INVALID_JSON", "message": "Request body must be valid JSON."})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"ok": False, "error_code": "INVALID_JSON", "message": "JSON body must be an object."})
                return

            chapter = body.get("chapter")
            if not isinstance(chapter, str):
                self._send_json(400, {"ok": False, "error_code": "INVALID_CHAPTER_ID", "message": "`chapter` must be a string."})
                return

            parsed_flags: Dict[str, bool] = {}
            for flag_name in ("sync_storyboard", "allow_fast_beat", "force"):
                raw_flag = body.get(flag_name, False)
                if not isinstance(raw_flag, bool):
                    self._send_json(
                        400,
                        {
                            "ok": False,
                            "error_code": "INVALID_FLAG",
                            "message": f"`{flag_name}` must be a JSON boolean.",
                        },
                    )
                    return
                parsed_flags[flag_name] = raw_flag

            status, resp = state.start_retake(
                job_id,
                chapter=chapter.strip(),
                sync_storyboard=parsed_flags["sync_storyboard"],
                allow_fast_beat=parsed_flags["allow_fast_beat"],
                force=parsed_flags["force"],
            )
            self._send_json(status, resp)

        def _serve_video(self, job_id: str) -> None:
            job_dir, _ = state.resolve_job_dir(job_id)
            if job_dir is None:
                self._send_json(404, {"ok": False, "error_code": "JOB_NOT_FOUND", "message": f"Job not found: {job_id}"})
                return
            video_path = job_dir / "final.mp4"
            if not video_path.is_file() or _has_user_symlink(video_path):
                self._send_json(404, {"ok": False, "error_code": "VIDEO_NOT_FOUND", "message": f"final.mp4 not found for {job_id}"})
                return

            file_size = video_path.stat().st_size
            range_hdr = self.headers.get("Range")
            start, end = 0, file_size - 1
            status = 200

            if range_hdr:
                m = _RANGE_RE.match(range_hdr.strip())
                if not m:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                s_str, e_str = m.group(1), m.group(2)
                if s_str == "" and e_str == "":
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                if s_str == "":
                    suffix = int(e_str)
                    start = max(0, file_size - suffix)
                    end = file_size - 1
                else:
                    start = int(s_str)
                    end = int(e_str) if e_str else file_size - 1
                if start >= file_size or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                status = 206

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()

            with video_path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except BrokenPipeError:
                        break
                    remaining -= len(chunk)

        def _serve_static(self, req_path: str) -> None:
            rel = req_path.lstrip("/") or "index.html"
            rel_parts = Path(rel).parts
            if "\x00" in rel or "\\" in rel or ".." in rel_parts:
                self._send_json(400, {"ok": False, "error_code": "INVALID_PATH", "message": "Invalid static path."})
                return
            if any(part.startswith(".") for part in rel_parts):
                self._send_json(404, {"ok": False, "error_code": "NOT_FOUND", "message": f"Asset not found: {rel}"})
                return

            dist = state.frontend_dist
            if _has_user_symlink(dist):
                self._send_json(403, {"ok": False, "error_code": "FORBIDDEN_PATH", "message": "Symlink not allowed in frontend dist path."})
                return

            dist_index = dist / "index.html"
            if not dist.is_dir() or (not dist_index.is_file() and not _has_user_symlink(dist_index)):
                # Zero-build built-in fallback console when frontend/dist is not yet compiled
                if rel == "index.html" or "." not in Path(rel).name:
                    fb = DEFAULT_FALLBACK_HTML
                    if fb.is_file() and not _has_user_symlink(fb):
                        data = fb.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.send_header("X-Frame-Options", "DENY")
                        self.send_header("X-KnowFlow-UI-Mode", "builtin-fallback")
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    self._send_json(
                        503,
                        {
                            "ok": False,
                            "error_code": "FRONTEND_NOT_BUILT",
                            "message": "Frontend dist not built and fallback console missing.",
                        },
                    )
                    return
                self._send_json(404, {"ok": False, "error_code": "NOT_FOUND", "message": f"Asset not found: {rel}"})
                return

            cand = dist / rel
            if _has_user_symlink(cand):
                self._send_json(403, {"ok": False, "error_code": "FORBIDDEN_PATH", "message": "Symlink not allowed in static asset path."})
                return
            if not cand.is_file():
                # SPA fallback to index.html for client-side routes without file extensions
                if "." not in Path(rel).name:
                    cand = dist / "index.html"
                else:
                    self._send_json(404, {"ok": False, "error_code": "NOT_FOUND", "message": f"Asset not found: {rel}"})
                    return

            if _has_user_symlink(cand):
                self._send_json(403, {"ok": False, "error_code": "FORBIDDEN_PATH", "message": "Symlink not allowed in static asset path."})
                return

            try:
                cand.resolve().relative_to(dist.resolve())
            except ValueError:
                self._send_json(403, {"ok": False, "error_code": "FORBIDDEN_PATH", "message": "Path escapes dist root."})
                return

            if not cand.is_file():
                self._send_json(404, {"ok": False, "error_code": "NOT_FOUND", "message": "index.html not found."})
                return

            ctype, _ = mimetypes.guess_type(str(cand))
            data = cand.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            if cand.suffix.lower() == ".html":
                self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

    return ConsoleRequestHandler


def create_console_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    jobs_root: Optional[Path] = None,
    refs_root: Optional[Path] = None,
    examples_root: Optional[Path] = None,
    frontend_dist: Optional[Path] = None,
    python_exe: Optional[str] = None,
) -> Tuple[ThreadingHTTPServer, ConsoleState]:
    if host.lower() not in _LOOPBACK_HOSTS:
        raise ValueError(f"KnowFlow console strictly binds to loopback only (127.0.0.1/localhost/::1), got {host!r}.")
    state = ConsoleState(
        jobs_root=jobs_root or (REPO_ROOT / "jobs"),
        refs_root=refs_root,
        examples_root=examples_root,
        frontend_dist=frontend_dist,
        python_exe=python_exe,
    )
    if host == "::1":
        class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6
        server: ThreadingHTTPServer = _IPv6ThreadingHTTPServer((host, port), _make_handler(state))
    else:
        server = ThreadingHTTPServer((host, port), _make_handler(state))
    return server, state


def _cmd_ui(args: argparse.Namespace) -> int:
    try:
        server, _ = create_console_server(
            host=args.host,
            port=args.port,
            jobs_root=Path(args.jobs_dir) if args.jobs_dir else None,
            refs_root=Path(args.refs_dir) if args.refs_dir else None,
        )
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    actual_port = server.server_address[1]
    host_disp = f"[{args.host}]" if ":" in args.host else args.host
    print(f"KnowFlow Studio Console running at http://{host_disp}:{actual_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def add_ui_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("ui", help="Launch local-only 1-page console server (M3-3)")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Loopback host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    p.add_argument("--jobs-dir", type=str, default=None, help="Jobs directory (default: ./jobs)")
    p.add_argument("--refs-dir", type=str, default=None, help="Local Import Manifests directory (default: ./refs)")
    p.set_defaults(func=_cmd_ui)
