#!/usr/bin/env python3
"""Thin CLI JSON-in / JSON-out dispatcher for the KnowFlow Studio Agent Skill (M3-1).

Strictly whitelists `run`, `retake`, and `ref` (`import-manifest`, `status`,
`analyze-account`, `analyze-video`, `analyze-visual`), invokes
`python -m backend.cli.main ... --json` with `shell=False`, and passes through
the CLI's JSON payload, `error_code`, and exit code verbatim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_REQUEST_BYTES: int = 256 * 1024  # 256 KiB safety cap
DEFAULT_TIMEOUT_S: float = 600.0
MAX_TIMEOUT_S: float = 3600.0
REPO_ROOT: Path = Path(__file__).resolve().parents[3]

_SECRET_RE = re.compile(
    r"(?i)(Authorization\s*:\s*\S+(?:\s+\S+)?|Bearer\s+[A-Za-z0-9._\-]{8,}|sk-[A-Za-z0-9_\-]{8,}|(api[_-]?key|token|secret)\s*[=:]\s*\S+)"
)


class SkillDispatchError(RuntimeError):
    """Structured skill-layer validation or execution error."""

    def __init__(self, code: str, message: str, *, exit_code: int = 2) -> None:
        self.code = code
        self.message = message
        self.exit_code = exit_code
        super().__init__(f"[{code}] {message}")


# Spec format per arg: (cli_flag_or_None_for_positional, expected_type, required)
# expected_type: "str" | "bool" | "int" | "float"
ArgSpec = Tuple[Optional[str], str, bool]

RUN_SPEC: Dict[str, ArgSpec] = {
    "input": (None, "str", False),
    "demo": ("--demo", "bool", False),
    "fixture_dir": ("--fixture-dir", "str", False),
    "job_dir": ("--job-dir", "str", False),
    "from_stage": ("--from-stage", "str", False),
    "until_stage": ("--until-stage", "str", False),
    "style_profile": ("--style-profile", "str", False),
    "prod": ("--prod", "bool", False),
    "allow_fast_beat": ("--allow-fast-beat", "bool", False),
    "allow_degraded": ("--allow-degraded", "bool", False),
    "voice_provider": ("--voice-provider", "str", False),
    "voice_id": ("--voice-id", "str", False),
    "aligner_provider": ("--aligner-provider", "str", False),
    "aligner_url": ("--aligner-url", "str", False),
    "render_stack": ("--render-stack", "str", False),
    "scale": ("--scale", "float", False),
    "fps": ("--fps", "int", False),
    "no_hardsub": ("--no-hardsub", "bool", False),
    "bgm": ("--bgm", "str", False),
    "bgm_gain_db": ("--bgm-gain-db", "float", False),
    "max_cost_usd": ("--max-cost-usd", "float", False),
    "force": ("--force", "bool", False),
    "no_fail_on_qa": ("--no-fail-on-qa", "bool", False),
}

RETAKE_SPEC: Dict[str, ArgSpec] = {
    "chapter": ("--chapter", "str", True),
    "job_dir": ("--job-dir", "str", True),
    "sync_storyboard": ("--sync-storyboard", "bool", False),
    "style_profile": ("--style-profile", "str", False),
    "prod": ("--prod", "bool", False),
    "allow_fast_beat": ("--allow-fast-beat", "bool", False),
    "allow_degraded": ("--allow-degraded", "bool", False),
    "voice_provider": ("--voice-provider", "str", False),
    "voice_id": ("--voice-id", "str", False),
    "aligner_provider": ("--aligner-provider", "str", False),
    "aligner_url": ("--aligner-url", "str", False),
    "render_stack": ("--render-stack", "str", False),
    "scale": ("--scale", "float", False),
    "fps": ("--fps", "int", False),
    "no_hardsub": ("--no-hardsub", "bool", False),
    "bgm": ("--bgm", "str", False),
    "bgm_gain_db": ("--bgm-gain-db", "float", False),
    "max_cost_usd": ("--max-cost-usd", "float", False),
    "force": ("--force", "bool", False),
    "no_fail_on_qa": ("--no-fail-on-qa", "bool", False),
}

REF_SPECS: Dict[str, Dict[str, ArgSpec]] = {
    "import-manifest": {
        "source_dir": (None, "str", True),
        "manifest": ("--manifest", "str", False),
        "manifest_id": ("--manifest-id", "str", False),
        "language": ("--language", "str", False),
        "prune_missing": ("--prune-missing", "bool", False),
    },
    "status": {
        "manifest": (None, "str", True),
    },
    "analyze-account": {
        "source_dir": (None, "str", True),
        "output_dir": ("--output-dir", "str", False),
        "output": ("--output", "str", False),
        "profile_name": ("--profile-name", "str", False),
        "max_transcripts": ("--max-transcripts", "int", False),
    },
    "analyze-video": {
        "media_path": (None, "str", True),
        "output_dir": ("--output-dir", "str", False),
        "asr_backend": ("--asr-backend", "str", False),
        "language": ("--language", "str", False),
        "max_cost_usd": ("--max-cost-usd", "float", False),
        "prod": ("--prod", "bool", False),
        "keep_audio": ("--keep-audio", "bool", False),
        "manifest": ("--manifest", "str", False),
        "item_id": ("--item-id", "str", False),
    },
    "analyze-visual": {
        "video_path": (None, "str", True),
        "output_dir": ("--output-dir", "str", False),
        "output": ("--output", "str", False),
        "transcript": ("--transcript", "str", False),
        "profile_name": ("--profile-name", "str", False),
        "vlm_backend": ("--vlm-backend", "str", False),
        "max_cost_usd": ("--max-cost-usd", "float", False),
        "prod": ("--prod", "bool", False),
        "interval_s": ("--interval-s", "float", False),
        "max_frames": ("--max-frames", "int", False),
        "max_long_edge": ("--max-long-edge", "int", False),
        "scdet_threshold": ("--scdet-threshold", "float", False),
        "keep_frames": ("--keep-frames", "bool", False),
        "manifest": ("--manifest", "str", False),
        "item_id": ("--item-id", "str", False),
    },
}

ALLOWED_TOP_KEYS = {"action", "subcommand", "args", "timeout_s"}


def _scrub_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _scrub_secrets_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return _scrub_secrets(obj)
    if isinstance(obj, list):
        return [_scrub_secrets_recursive(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_secrets_recursive(v) for k, v in obj.items()}
    return obj


_MACOS_SYSTEM_ROOT_SYMLINKS: Dict[str, Tuple[str, ...]] = {
    "/tmp": ("private/tmp", "/private/tmp"),
    "/var": ("private/var", "/private/var"),
    "/etc": ("private/etc", "/private/etc"),
}


def _is_macos_system_root_symlink(path: Path) -> bool:
    """Allow standard macOS OS-level root symlinks (/tmp, /var, /etc -> private/*)."""
    if sys.platform != "darwin":
        return False
    allowed_targets = _MACOS_SYSTEM_ROOT_SYMLINKS.get(str(path))
    if not allowed_targets:
        return False
    try:
        return os.readlink(path) in allowed_targets
    except OSError:
        return False


def _check_no_user_symlink(path: Path, *, label: str) -> Path:
    """Verify neither `path` nor any ancestor is a user symlink (walking before `..` collapse).

    On macOS (`sys.platform == "darwin"`), standard OS root symlinks
    (`/tmp -> private/tmp`, `/var -> private/var`, `/etc -> private/etc`) are allowed;
    all user-level symlinks at any depth remain strictly forbidden.
    """
    path_str = str(path)
    if not path_str.strip() or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in path_str):
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"{label} path contains invalid characters.")

    if path.drive and not path.root:
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"{label} must not be a drive-relative path: {path}")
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
        except OSError as exc:
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Cannot inspect {label} path: {exc}") from exc
        if is_sym and not _is_macos_system_root_symlink(cur):
            raise SkillDispatchError("REF_SYMLINK_FORBIDDEN", f"Symlink not allowed in {label} path: {cur}")
    return cur


def _validate_str(key: str, val: Any) -> str:
    if not isinstance(val, str) or not val.strip():
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Argument {key!r} must be a non-empty string.")
    if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in val):
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Argument {key!r} contains forbidden control characters.")
    return val


def _validate_typed_arg(key: str, val: Any, expected: str) -> Any:
    if expected == "str":
        return _validate_str(key, val)
    if expected == "bool":
        if not isinstance(val, bool):
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Argument {key!r} must be a boolean.")
        return val
    if expected == "int":
        if isinstance(val, bool) or not isinstance(val, int):
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Argument {key!r} must be an integer.")
        return val
    if expected == "float":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Argument {key!r} must be a finite number.")
        fval = float(val)
        if not math.isfinite(fval):
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Argument {key!r} must be finite (got {val!r}).")
        return fval
    raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Unsupported arg type {expected!r} for {key!r}.")


def build_cli_argv(request: Dict[str, Any], *, python_exe: Optional[str] = None) -> Tuple[List[str], float]:
    """Validate a JSON skill request and build a safe `shell=False` argv list for `backend.cli.main`."""
    if not isinstance(request, dict):
        raise SkillDispatchError("SKILL_INVALID_REQUEST", "Request root must be a JSON object.")

    extra_top = sorted(set(request.keys()) - ALLOWED_TOP_KEYS)
    if extra_top:
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Unknown top-level request keys: {extra_top}")

    action = request.get("action")
    if not isinstance(action, str) or action not in ("run", "retake", "ref"):
        raise SkillDispatchError(
            "SKILL_UNKNOWN_ACTION",
            f"Unsupported action {action!r}; expected one of ['run', 'retake', 'ref'].",
        )

    raw_timeout = request.get("timeout_s", DEFAULT_TIMEOUT_S)
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
        raise SkillDispatchError("SKILL_INVALID_REQUEST", "timeout_s must be a positive finite number.")
    timeout_s = float(raw_timeout)
    if not math.isfinite(timeout_s) or timeout_s <= 0.0 or timeout_s > MAX_TIMEOUT_S:
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"timeout_s must be in (0, {MAX_TIMEOUT_S}], got {raw_timeout!r}.")

    raw_args = request.get("args", {})
    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, dict):
        raise SkillDispatchError("SKILL_INVALID_REQUEST", "`args` must be a JSON object.")

    py = python_exe or sys.executable
    argv: List[str] = [py, "-m", "backend.cli.main", action]

    if action == "ref":
        sub = request.get("subcommand")
        if not isinstance(sub, str) or sub not in REF_SPECS:
            raise SkillDispatchError(
                "SKILL_UNKNOWN_ACTION",
                f"For action='ref', `subcommand` must be one of {sorted(REF_SPECS.keys())}, got {sub!r}.",
            )
        argv.append(sub)
        spec = REF_SPECS[sub]
        # Mutual exclusion guard matching argparse
        if sub in ("analyze-account", "analyze-visual") and raw_args.get("output_dir") is not None and raw_args.get("output") is not None:
            raise SkillDispatchError(
                "SKILL_INVALID_REQUEST",
                f"ref {sub}: `output_dir` and `output` are mutually exclusive.",
            )
    else:
        if request.get("subcommand") is not None:
            raise SkillDispatchError(
                "SKILL_INVALID_REQUEST",
                f"`subcommand` is only valid when action='ref' (got action={action!r}).",
            )
        spec = RUN_SPEC if action == "run" else RETAKE_SPEC

    unknown_args = sorted(set(raw_args.keys()) - set(spec.keys()))
    if unknown_args:
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Unknown arguments for {action}: {unknown_args}")

    # Check required fields first
    for key, (_, _, required) in spec.items():
        if required and raw_args.get(key) is None:
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Missing required argument {key!r}.")

    positionals: List[str] = []
    for key, (flag, expected_type, _) in spec.items():
        val = raw_args.get(key)
        if val is None:
            continue
        typed_val = _validate_typed_arg(key, val, expected_type)
        if flag is None:
            positionals.append(str(typed_val))
        elif expected_type == "bool":
            if typed_val:
                argv.append(flag)
        else:
            # Use `--flag=value` so values starting with `-` (e.g. negative bgm_gain_db or dash paths) parse unambiguously
            argv.append(f"{flag}={typed_val}")

    argv.append("--json")
    if positionals:
        argv.append("--")
        argv.extend(positionals)

    return argv, timeout_s


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _extract_json_object(raw_out: str) -> Optional[Dict[str, Any]]:
    """Parse strict JSON dict from stdout, tolerating leading non-JSON warning lines."""
    if not raw_out:
        return None
    try:
        obj = json.loads(raw_out, parse_constant=_reject_nonfinite_json_constant)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass

    decoder = json.JSONDecoder(parse_constant=_reject_nonfinite_json_constant)
    idx = 0
    last_obj: Optional[Dict[str, Any]] = None
    while True:
        brace = raw_out.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw_out, brace)
            if isinstance(obj, dict):
                last_obj = obj
            idx = end
        except (json.JSONDecodeError, ValueError):
            idx = brace + 1
    return last_obj


def dispatch_request(
    request: Dict[str, Any],
    *,
    python_exe: Optional[str] = None,
    cwd: Optional[Path | str] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Execute a validated KnowFlow skill JSON request and return `(exit_code, json_payload)`."""
    try:
        argv, timeout_s = build_cli_argv(request, python_exe=python_exe)
    except SkillDispatchError as exc:
        return exc.exit_code, {"ok": False, "error_code": exc.code, "message": exc.message}

    if cwd is not None:
        if not isinstance(cwd, (str, Path)) or not str(cwd).strip():
            return 2, {
                "ok": False,
                "error_code": "SKILL_INVALID_REQUEST",
                "message": "cwd must be a non-empty directory path.",
            }
        try:
            cwd_abs = _check_no_user_symlink(Path(cwd), label="cwd")
        except SkillDispatchError as exc:
            return exc.exit_code, {"ok": False, "error_code": exc.code, "message": exc.message}
        if not cwd_abs.is_dir():
            return 2, {
                "ok": False,
                "error_code": "SKILL_INVALID_REQUEST",
                "message": f"cwd directory not found: {cwd}",
            }
        run_cwd = str(cwd_abs)
    else:
        run_cwd = str(REPO_ROOT)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str

    try:
        proc = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=run_cwd,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return 124, {
            "ok": False,
            "error_code": "SKILL_TIMEOUT",
            "message": f"KnowFlow CLI timed out after {timeout_s:g}s.",
        }
    except OSError as exc:
        return 1, {
            "ok": False,
            "error_code": "CLI_LAUNCH_ERROR",
            "message": _scrub_secrets(f"Failed to launch KnowFlow CLI: {exc}"),
        }

    raw_out = (proc.stdout or "").strip()
    raw_err = (proc.stderr or "").strip()

    parsed = _extract_json_object(raw_out)

    if proc.returncode == 0 and parsed is not None:
        scrubbed = _scrub_secrets_recursive(parsed)
        if scrubbed.get("ok") is False:
            # Defensive: never report exit_code=0 when payload explicitly says ok=False; always scrub secrets
            err_code = scrubbed.get("error_code")
            if isinstance(err_code, str) and err_code.strip():
                return 1, {
                    "ok": False,
                    "error_code": err_code,
                    "message": _scrub_secrets(str(scrubbed.get("message") or "")),
                }
            return 1, scrubbed
        return 0, scrubbed

    # Failure path: pass through CLI's structured error_code & message verbatim whenever present
    if parsed is not None and isinstance(parsed.get("error_code"), str) and parsed["error_code"].strip():
        rc = proc.returncode if proc.returncode != 0 else 1
        return rc, {
            "ok": False,
            "error_code": parsed["error_code"],
            "message": _scrub_secrets(str(parsed.get("message") or "")),
        }

    err_code = "CLI_USAGE_ERROR" if proc.returncode == 2 else "CLI_EXECUTION_ERROR"
    detail = raw_err or raw_out or f"CLI exited with status {proc.returncode} without JSON output."
    return (proc.returncode if proc.returncode != 0 else 1), {
        "ok": False,
        "error_code": err_code,
        "message": _scrub_secrets(detail[:1000]),
    }


def _read_request_payload(args: argparse.Namespace) -> Dict[str, Any]:
    if args.request is not None:
        try:
            raw_bytes = args.request.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Request is not valid UTF-8: {exc}") from exc
        if len(raw_bytes) > MAX_REQUEST_BYTES:
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Request exceeds {MAX_REQUEST_BYTES} bytes limit.")
        raw_text = args.request.removeprefix("\ufeff")
    elif args.request_file is not None:
        if not isinstance(args.request_file, str) or not args.request_file.strip():
            raise SkillDispatchError("SKILL_INVALID_REQUEST", "request_file must be a non-empty file path.")
        p = Path(args.request_file)
        cur = _check_no_user_symlink(p, label="request_file")
        if not cur.is_file():
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"request_file not found: {p}")
        if cur.stat().st_size > MAX_REQUEST_BYTES:
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"request_file exceeds {MAX_REQUEST_BYTES} bytes limit.")
        try:
            raw_text = cur.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Cannot read request_file: {exc}") from exc
    else:
        buf = getattr(sys.stdin, "buffer", None)
        if buf is not None:
            raw_bytes = buf.read(MAX_REQUEST_BYTES + 1)
            if len(raw_bytes) > MAX_REQUEST_BYTES:
                raise SkillDispatchError("SKILL_INVALID_REQUEST", f"stdin request exceeds {MAX_REQUEST_BYTES} bytes limit.")
            try:
                raw_text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise SkillDispatchError("SKILL_INVALID_REQUEST", f"stdin request is not valid UTF-8: {exc}") from exc
        else:
            raw_text = sys.stdin.read(MAX_REQUEST_BYTES + 1).removeprefix("\ufeff")
            if len(raw_text.encode("utf-8")) > MAX_REQUEST_BYTES:
                raise SkillDispatchError("SKILL_INVALID_REQUEST", f"stdin request exceeds {MAX_REQUEST_BYTES} bytes limit.")

    if not raw_text.strip():
        raise SkillDispatchError("SKILL_INVALID_REQUEST", "Empty JSON request.")
    try:
        data = json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise SkillDispatchError("SKILL_INVALID_REQUEST", f"Invalid JSON request: {exc}") from exc
    if not isinstance(data, dict):
        raise SkillDispatchError("SKILL_INVALID_REQUEST", "JSON request root must be an object.")
    return data


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # type: ignore[override]
        raise SkillDispatchError("CLI_USAGE_ERROR", message, exit_code=2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _JsonArgumentParser(
        prog="knowflow-skill",
        description="Thin CLI JSON-in / JSON-out wrapper for KnowFlow Studio (`run`, `retake`, `ref`).",
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--request", type=str, default=None, help="Inline JSON request string")
    src.add_argument("--request-file", type=str, default=None, help="Path to JSON request file")
    parser.add_argument("--cwd", type=str, default=None, help="Optional working directory override")
    try:
        args = parser.parse_args(argv)
    except SkillDispatchError as exc:
        _emit_json({"ok": False, "error_code": exc.code, "message": exc.message})
        return exc.exit_code

    try:
        req = _read_request_payload(args)
    except SkillDispatchError as exc:
        _emit_json({"ok": False, "error_code": exc.code, "message": exc.message})
        return exc.exit_code

    rc, payload = dispatch_request(req, cwd=args.cwd)
    _emit_json(payload)
    return rc


def _emit_json(payload: Dict[str, Any]) -> None:
    """Emit strict JSON to stdout safely across POSIX and legacy Windows codepages."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        print(text)
    except UnicodeEncodeError:
        print(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
