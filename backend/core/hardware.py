"""HardwareProbe v2 & `knowflow doctor` host environment diagnostics.

Checks:
- `arch`, `os`, `python_version`, `cpu_count`, `vram_free_mb`
- `~/.cache/knowflow/` font (Noto Sans CJK SC Regular/Bold + OFL.txt + SHA-256) & CC0 audio cache
- Host FFmpeg presence, `libass` (`subtitles`/`ass`) & `loudnorm` filter support, plus a real 1s
  smoke encode (`yuv420p`, CFR 30fps, `loudnorm`, `+faststart`), printing platform-specific install
  commands when missing
- `asr_backend` readiness (`openai_compat` API key or local `qwen_asr`)
- Explicit notice that `Edge-TTS` is strictly dev-only smoke (`DEV_POLYPHONE_BYPASSED`)
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .security import Scrubber, build_default_scrubber
from .storage import sha256_file

DEFAULT_CACHE_DIR = Path("~/.cache/knowflow").expanduser()


@dataclass
class FFmpegProbeResult:
    available: bool
    ffmpeg_path: Optional[str] = None
    ffprobe_path: Optional[str] = None
    version_line: Optional[str] = None
    has_libass: bool = False
    has_loudnorm: bool = False
    smoke_encode_passed: bool = False
    smoke_error: Optional[str] = None
    install_hint: Optional[str] = None


@dataclass
class CacheIntegrityResult:
    cache_dir: str
    manifest_present: bool
    fonts_ok: bool
    audio_ok: bool
    missing_items: List[str] = field(default_factory=list)
    checksum_mismatches: List[str] = field(default_factory=list)


@dataclass
class HardwareProbeReport:
    os_name: str
    os_release: str
    arch: str
    python_version: str
    cpu_count: int
    vram_free_mb: Optional[int]
    vram_note: str
    ffmpeg: FFmpegProbeResult
    cache: CacheIntegrityResult
    asr_backend: Dict[str, Any]
    tts_notice: str
    overall_ready: bool
    issues: List[str] = field(default_factory=list)


def ffmpeg_install_hint(os_name: Optional[str] = None) -> str:
    sys_name = (os_name or platform.system()).lower()
    if "darwin" in sys_name or "mac" in sys_name:
        return "brew install ffmpeg (ensure libass & loudnorm are enabled; verify via `ffmpeg -filters | grep -E 'subtitles|loudnorm'`)"
    if "windows" in sys_name:
        return "winget install Gyan.FFmpeg  (full build includes libass and loudnorm)"
    return "sudo apt-get update && sudo apt-get install -y ffmpeg libass-dev"


def _probe_vram_free_mb() -> tuple[Optional[int], str]:
    """Detect free GPU VRAM in MB via nvidia-smi when present; avoid importing torch."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                vals = [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
                if vals:
                    return max(vals), "nvidia-smi"
        except Exception:
            pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return None, "apple_silicon_unified_memory"
    return None, "no_discrete_nvidia_gpu_detected"


def probe_ffmpeg(*, run_smoke_encode: bool = True) -> FFmpegProbeResult:
    """Verify host FFmpeg has `libass` & `loudnorm` and passes a 1-second smoke encode."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    hint = ffmpeg_install_hint()

    if not ffmpeg_path or not ffprobe_path:
        return FFmpegProbeResult(
            available=False,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            smoke_error="ffmpeg or ffprobe not found in PATH",
            install_hint=hint,
        )

    version_line: Optional[str] = None
    try:
        v_proc = subprocess.run([ffmpeg_path, "-version"], capture_output=True, text=True, timeout=5, check=False)
        if v_proc.stdout:
            version_line = v_proc.stdout.splitlines()[0].strip()
    except Exception as exc:
        return FFmpegProbeResult(
            available=False,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            smoke_error=f"ffmpeg -version failed: {exc}",
            install_hint=hint,
        )

    has_libass = False
    has_loudnorm = False
    try:
        f_proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        filters_out = f_proc.stdout + "\n" + f_proc.stderr
        has_libass = (" subtitles " in filters_out) or (" ass " in filters_out)
        has_loudnorm = " loudnorm " in filters_out
    except Exception as exc:
        return FFmpegProbeResult(
            available=True,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            version_line=version_line,
            smoke_error=f"ffmpeg -filters failed: {exc}",
            install_hint=hint,
        )

    smoke_ok = False
    smoke_err: Optional[str] = None
    if run_smoke_encode and has_loudnorm:
        with tempfile.TemporaryDirectory(prefix="knowflow_doctor_") as tmpdir:
            out_mp4 = Path(tmpdir) / "smoke.mp4"
            cmd = [
                ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=320x180:r=30:d=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1",
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            try:
                s_proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
                if s_proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
                    smoke_ok = True
                else:
                    smoke_err = (s_proc.stderr or f"exit_code={s_proc.returncode}").strip()[:300]
            except Exception as exc:
                smoke_err = str(exc)
    elif run_smoke_encode and not has_loudnorm:
        smoke_err = "Skipped smoke encode because loudnorm filter is missing."

    return FFmpegProbeResult(
        available=True,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        version_line=version_line,
        has_libass=has_libass,
        has_loudnorm=has_loudnorm,
        smoke_encode_passed=smoke_ok,
        smoke_error=smoke_err,
        install_hint=None if (has_libass and has_loudnorm and (smoke_ok or not run_smoke_encode)) else hint,
    )


def verify_cache_integrity(cache_dir: Optional[Path | str] = None) -> CacheIntegrityResult:
    """Verify `~/.cache/knowflow/` fonts (Noto Sans CJK SC + OFL.txt + SHA-256) and CC0 audio pack."""
    root = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_CACHE_DIR
    manifest_path = root / "manifest.json"
    missing: List[str] = []
    mismatches: List[str] = []

    if not manifest_path.exists():
        return CacheIntegrityResult(
            cache_dir=str(root),
            manifest_present=False,
            fonts_ok=False,
            audio_ok=False,
            missing_items=["manifest.json (run `knowflow setup`)"],
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return CacheIntegrityResult(
            cache_dir=str(root),
            manifest_present=True,
            fonts_ok=False,
            audio_ok=False,
            missing_items=[f"manifest.json invalid JSON: {exc}"],
        )

    if not isinstance(manifest, dict):
        return CacheIntegrityResult(
            cache_dir=str(root),
            manifest_present=True,
            fonts_ok=False,
            audio_ok=False,
            missing_items=["manifest.json root must be a JSON object"],
        )

    fonts_section = manifest.get("fonts", [])
    audio_section = manifest.get("audio", [])
    fonts_ok = isinstance(fonts_section, list) and bool(fonts_section)
    audio_ok = isinstance(audio_section, list) and bool(audio_section)

    root_resolved = root.resolve()
    for section_name, items in (("fonts", fonts_section), ("audio", audio_section)):
        if not isinstance(items, list):
            mismatches.append(f"{section_name}: expected list in manifest.json")
            if section_name == "fonts":
                fonts_ok = False
            else:
                audio_ok = False
            continue
        for item in items:
            if not isinstance(item, dict):
                mismatches.append(f"{section_name}: non-object entry in manifest.json")
                if section_name == "fonts":
                    fonts_ok = False
                else:
                    audio_ok = False
                continue
            rel = str(item.get("rel_path", "")).strip()
            expected_sha = str(item.get("sha256") or "").strip()
            if not rel:
                missing.append(f"<empty {section_name} entry>")
                if section_name == "fonts":
                    fonts_ok = False
                else:
                    audio_ok = False
                continue
            full_path = (root / rel).resolve()
            try:
                full_path.relative_to(root_resolved)
            except ValueError:
                mismatches.append(f"{rel}: path escapes cache_dir")
                if section_name == "fonts":
                    fonts_ok = False
                else:
                    audio_ok = False
                continue
            if not full_path.exists():
                missing.append(rel)
                if section_name == "fonts":
                    fonts_ok = False
                else:
                    audio_ok = False
                continue
            if not full_path.is_file():
                mismatches.append(f"{rel}: not a regular file")
                if section_name == "fonts":
                    fonts_ok = False
                else:
                    audio_ok = False
                continue
            if not expected_sha:
                mismatches.append(f"{rel}: missing sha256 in manifest.json")
                if section_name == "fonts":
                    fonts_ok = False
                else:
                    audio_ok = False
                continue
            actual_sha = sha256_file(full_path)
            if actual_sha != expected_sha:
                mismatches.append(f"{rel}: expected {expected_sha[:12]}, got {actual_sha[:12]}")
                if section_name == "fonts":
                    fonts_ok = False
                else:
                    audio_ok = False

    ofl_path = root / "fonts" / "OFL.txt"
    if not ofl_path.exists():
        missing.append("fonts/OFL.txt")
        fonts_ok = False

    return CacheIntegrityResult(
        cache_dir=str(root),
        manifest_present=True,
        fonts_ok=fonts_ok,
        audio_ok=audio_ok,
        missing_items=missing,
        checksum_mismatches=mismatches,
    )


def _sanitize_single_line(text: str, *, max_len: int = 128) -> str:
    import unicodedata

    cleaned = "".join(
        " " if (ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in ("Cc", "Cf")) else ch
        for ch in text
    ).strip()
    return cleaned[:max_len]


def _probe_asr_backend(scrubber: Optional[Scrubber] = None) -> Dict[str, Any]:
    import importlib.util

    scrub = scrubber or build_default_scrubber()
    raw_selected = (os.environ.get("KNOWFLOW_ASR_BACKEND") or "").strip()
    if not raw_selected:
        selected = "openai_compat"
        is_known_backend = True
    elif raw_selected.lower() in ("openai_compat", "qwen3_asr", "dev_stub"):
        selected = raw_selected.lower()
        is_known_backend = True
    else:
        # Unknown backend (including control/bidi chars): scrub + sanitize strictly for safe display/warning
        selected = _sanitize_single_line(scrub.scrub_text(raw_selected)) or "<invalid>"
        is_known_backend = False
    has_openai_key = bool((os.environ.get("OPENAI_API_KEY") or "").strip() or (os.environ.get("KNOWFLOW_ASR_API_KEY") or "").strip())
    raw_base_url = (
        os.environ.get("KNOWFLOW_ASR_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    qwen3_installed = importlib.util.find_spec("qwen_asr") is not None
    aligner_url = os.environ.get("KNOWFLOW_ALIGNER_URL")
    ready = is_known_backend and (
        (selected == "openai_compat" and has_openai_key) or (selected == "qwen3_asr" and qwen3_installed)
    )
    asr_warning: Optional[str] = None
    if is_known_backend and selected == "dev_stub":
        asr_warning = "DEV_STUB_ASR_SELECTED: dev_stub is strictly dev-only and forbidden in --prod."
    elif not is_known_backend:
        asr_warning = f"ASR_UNKNOWN_BACKEND: unsupported KNOWFLOW_ASR_BACKEND={selected!r} (expected openai_compat or qwen3_asr)."
    return {
        "default_backend": "openai_compat",
        "selected_backend": selected,
        "openai_compat_configured": has_openai_key,
        "openai_compat_base_url": _sanitize_single_line(scrub.scrub_text(raw_base_url), max_len=256),
        "qwen3_asr_installed": qwen3_installed,
        "ready": ready,
        "warning": asr_warning,
        "remote_aligner_url_configured": bool(aligner_url),
        "optional_local_qwen_asr_extra": "install via `pip install -e '.[asr]'` on GPU/Apple Silicon node",
    }


def run_hardware_probe(
    *,
    cache_dir: Optional[Path | str] = None,
    run_smoke_encode: bool = True,
    scrubber: Optional[Scrubber] = None,
) -> HardwareProbeReport:
    """Run HardwareProbe v2 and return a structured, scrubbed diagnostic report."""
    scrub = scrubber or build_default_scrubber()
    vram_mb, vram_note = _probe_vram_free_mb()
    ff = probe_ffmpeg(run_smoke_encode=run_smoke_encode)
    cache = verify_cache_integrity(cache_dir=cache_dir)
    asr = _probe_asr_backend(scrubber=scrub)

    issues: List[str] = []
    if not ff.available:
        issues.append(f"FFmpeg missing: {ff.install_hint}")
    else:
        if not ff.has_libass:
            issues.append(f"FFmpeg missing `libass` (`subtitles`/`ass`) filter: {ff.install_hint}")
        if not ff.has_loudnorm:
            issues.append(f"FFmpeg missing `loudnorm` filter: {ff.install_hint}")
        if run_smoke_encode and not ff.smoke_encode_passed:
            issues.append(f"FFmpeg 1s smoke encode failed: {ff.smoke_error}")

    if not cache.manifest_present or not cache.fonts_ok or not cache.audio_ok:
        issues.append("Cache ~/.cache/knowflow/ incomplete; run `knowflow setup`.")
    if isinstance(asr.get("warning"), str) and asr["warning"].startswith("ASR_UNKNOWN_BACKEND:"):
        issues.append(asr["warning"])

    # Scrub paths containing local usernames before returning
    ff.ffmpeg_path = scrub.scrub_text(ff.ffmpeg_path) if ff.ffmpeg_path else None
    ff.ffprobe_path = scrub.scrub_text(ff.ffprobe_path) if ff.ffprobe_path else None
    cache.cache_dir = scrub.scrub_text(cache.cache_dir)

    return HardwareProbeReport(
        os_name=platform.system(),
        os_release=platform.release(),
        arch=platform.machine(),
        python_version=sys.version.split()[0],
        cpu_count=os.cpu_count() or 1,
        vram_free_mb=vram_mb,
        vram_note=vram_note,
        ffmpeg=ff,
        cache=cache,
        asr_backend=asr,
        tts_notice=(
            "Edge-TTS is strictly DEV-ONLY smoke testing (ignores pron_override and logs "
            "DEV_POLYPHONE_BYPASSED). Production narration uses Fish Audio."
        ),
        overall_ready=(len(issues) == 0),
        issues=[scrub.scrub_text(i) for i in issues],
    )


def format_doctor_report(report: HardwareProbeReport) -> str:
    """Render a concise human-readable `knowflow doctor` diagnostic summary."""
    ff = report.ffmpeg
    c = report.cache
    lines = [
        "=== KnowFlow Studio Doctor (HardwareProbe v2) ===",
        f"Host      : {report.os_name} {report.os_release} ({report.arch}) | Python {report.python_version} | CPUs={report.cpu_count}",
        f"VRAM Free : {report.vram_free_mb} MB ({report.vram_note})" if report.vram_free_mb is not None else f"VRAM Free : N/A ({report.vram_note})",
        f"FFmpeg    : {'OK' if ff.available else 'MISSING'} | libass={'OK' if ff.has_libass else 'MISSING'} | loudnorm={'OK' if ff.has_loudnorm else 'MISSING'} | 1s-smoke={'PASS' if ff.smoke_encode_passed else 'FAIL'}",
        f"Cache     : {c.cache_dir} | manifest={'OK' if c.manifest_present else 'MISSING'} | fonts={'OK' if c.fonts_ok else 'MISSING'} | cc0_audio={'OK' if c.audio_ok else 'MISSING'}",
        f"ASR       : selected={report.asr_backend.get('selected_backend', report.asr_backend['default_backend'])} | ready={'YES' if report.asr_backend.get('ready') else 'NO'} | openai_key={'SET' if report.asr_backend['openai_compat_configured'] else 'UNSET'} | qwen3_asr={'INSTALLED' if report.asr_backend.get('qwen3_asr_installed') else 'NOT_INSTALLED'}" + (f" | WARN: {report.asr_backend['warning']}" if report.asr_backend.get('warning') else ""),
        f"TTS Note  : {report.tts_notice}",
    ]
    if report.issues:
        lines.append("Issues:")
        for issue in report.issues:
            lines.append(f"  - {issue}")
    else:
        lines.append("Status    : READY")
    return "\n".join(lines)


def report_to_dict(report: HardwareProbeReport) -> Dict[str, Any]:
    return asdict(report)
