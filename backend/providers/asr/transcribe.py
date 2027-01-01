"""M2-1 Explicit `asr_backend` Transcription Adapters (`openai_compat` default + optional local `qwen3_asr`).

Used by `knowflow ref analyze-video` and probed by `knowflow doctor`:
- Default: `OpenAICompatAsrProvider` calling `<base_url>/audio/transcriptions` (OpenAI Whisper-compatible
  multipart upload), integrated with `CostGuard` (`--max-cost-usd`), `TelemetryRecorder`, SSRF guard,
  and secret scrubbing.
- Optional local `[asr]` extra: `Qwen3AsrLocalProvider` (lazy runtime check; never requires torch on core).
- Dev-only: `DevStubAsrProvider` (strictly forbidden when `prod=True`).
"""

from __future__ import annotations

import importlib.util
import json
import math
import mimetypes
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple, Union, runtime_checkable

from backend.core.telemetry import CostCategory, CostGuard, TelemetryRecorder
from backend.providers.asr.base import (
    AsrError,
    AsrNoRedirectHandler,
    scrub_asr_secret,
    validate_asr_endpoint_url,
)
from backend.providers.llm.openai_compat import parse_retry_after_seconds

DEFAULT_ASR_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ASR_MODEL = "whisper-1"
DEFAULT_ASR_USD_PER_MIN = 0.006
DEFAULT_MAX_UPLOAD_MB = 25.0
HARD_MAX_UPLOAD_MB = 50.0
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_ERROR_RESPONSE_BYTES = 65536

AsrTransportResponse = Union[Tuple[int, bytes], Tuple[int, Mapping[str, str], bytes]]


@dataclass(frozen=True)
class TranscriptSegment:
    """Timestamped ASR transcript segment in integer milliseconds."""

    start_ms: int
    end_ms: int
    text: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.start_ms, bool)
            or isinstance(self.end_ms, bool)
            or not isinstance(self.start_ms, int)
            or not isinstance(self.end_ms, int)
        ):
            raise ValueError(f"Segment timestamps must be int (not bool): start_ms={self.start_ms!r}, end_ms={self.end_ms!r}")
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            raise ValueError(f"Invalid segment timestamps: start_ms={self.start_ms}, end_ms={self.end_ms}")


@dataclass(frozen=True)
class TranscriptResult:
    """Structured result returned by an `asr_backend` transcription call."""

    provider: str
    model: str
    language: str
    text: str
    segments: List[TranscriptSegment]
    duration_ms: int
    cost_usd: float = 0.0
    warnings: List[str] = field(default_factory=list)


@runtime_checkable
class AsrTranscriptionProvider(Protocol):
    """Provider-agnostic ASR transcription interface for `knowflow ref`."""

    name: str
    model: str
    dev_only: bool

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "zh",
        prod: bool = False,
        cost_guard: Optional[CostGuard] = None,
        telemetry: Optional[TelemetryRecorder] = None,
    ) -> TranscriptResult:  # pragma: no cover - Protocol stub
        ...


def _probe_duration_ms_ffprobe(audio_path: Path) -> Optional[int]:
    """Query true container duration via ffprobe when available; return None on failure."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            raw = (proc.stdout or "").strip()
            if raw:
                secs = float(raw)
                if math.isfinite(secs) and 0.0 < secs <= 86400.0 * 365:
                    return max(1, int(round(secs * 1000.0)))
    except Exception:
        return None
    return None


def estimate_audio_duration_ms(audio_path: Path) -> int:
    """Best-effort fail-safe audio duration estimate.

    - WAV: exact header frame count when readable and non-empty; on corrupt/misnamed `.wav`, falls
      through to `ffprobe`.
    - Non-WAV (or failed WAV header): `ffprobe` true container duration first; if unavailable or
      unreadable, falls back to an ultra-low-bitrate speech floor (1000 B/s = 8 kbps) so
      `CostGuard.check_pre_call` stays fail-safe even for 8-16 kbps voice recordings.
    """
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                if sr > 0 and n_frames > 0:
                    return max(1, int(round(n_frames * 1000.0 / sr)))
        except Exception:
            pass
    probed = _probe_duration_ms_ffprobe(audio_path)
    if probed is not None:
        return probed
    # Conservative fail-safe ultra-low-bitrate speech fallback (1000 B/s = 8 kbps)
    try:
        size = audio_path.stat().st_size
        return max(1000, int(round((size / 1000.0) * 1000.0)))
    except OSError:
        return 1000


def _validate_no_control_chars(value: str, *, field_name: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise AsrError("ASR_INVALID_ARGUMENT", f"ASR {field_name} must be a string.")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise AsrError(
            "ASR_INVALID_ARGUMENT",
            f"ASR {field_name} must not contain control characters (CR/LF/NUL).",
        )
    cleaned = value.strip()
    if not allow_empty and not cleaned:
        raise AsrError("ASR_INVALID_ARGUMENT", f"ASR {field_name} must be non-empty.")
    return cleaned


def _validate_audio_file(audio_path: Path, *, max_upload_mb: float) -> Tuple[Path, int]:
    if audio_path.is_symlink():
        raise AsrError("ASR_SYMLINK_FORBIDDEN", f"Symlink audio file is forbidden: {audio_path.name}")
    if not audio_path.is_file():
        raise AsrError("ASR_AUDIO_NOT_FOUND", f"Audio file not found: {audio_path}")
    size_bytes = audio_path.stat().st_size
    if size_bytes <= 0:
        raise AsrError("ASR_AUDIO_EMPTY", f"Audio file is empty: {audio_path.name}")
    limit_bytes = int(min(max_upload_mb, HARD_MAX_UPLOAD_MB) * 1024 * 1024)
    if size_bytes > limit_bytes:
        raise AsrError(
            "ASR_AUDIO_TOO_LARGE",
            f"Audio file {audio_path.name} ({size_bytes} bytes) exceeds upload limit ({limit_bytes} bytes).",
        )
    return audio_path, size_bytes


def _build_multipart_body(
    fields: Mapping[str, str],
    *,
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str,
) -> Tuple[str, bytes]:
    boundary = f"----KnowFlowAsrBoundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []
    for k, v in fields.items():
        safe_k = str(k).replace('"', "_").replace("\\", "_").replace(";", "_").replace("\r", "_").replace("\n", "_")
        safe_v = str(v).replace("\r", " ").replace("\n", " ")
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{safe_k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{safe_v}\r\n".encode("utf-8"))

    safe_name = (
        filename.replace('"', "_")
        .replace("\\", "_")
        .replace(";", "_")
        .replace("\r", "_")
        .replace("\n", "_")
    )
    safe_file_field = (
        str(file_field)
        .replace('"', "_")
        .replace("\\", "_")
        .replace(";", "_")
        .replace("\r", "_")
        .replace("\n", "_")
    )
    safe_content_type = str(content_type).replace("\r", "").replace("\n", "").strip() or "application/octet-stream"
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{safe_file_field}"; filename="{safe_name}"\r\n'.encode("utf-8")
    )
    chunks.append(f"Content-Type: {safe_content_type}\r\n\r\n".encode("utf-8"))
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def _parse_openai_transcription_payload(
    raw_bytes: bytes,
    *,
    fallback_dur_ms: int,
    fallback_lang: str,
    provider: str,
    model: str,
    cost_usd: float,
) -> TranscriptResult:
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise AsrError("ASR_INVALID_JSON", f"ASR response is not valid UTF-8 JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise AsrError("ASR_INVALID_RESPONSE", "ASR JSON response must be an object.")

    raw_text = data.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    raw_lang = data.get("language")
    lang = (raw_lang.strip() if isinstance(raw_lang, str) and raw_lang.strip() else fallback_lang)

    raw_dur = data.get("duration")
    dur_ms = max(0, int(fallback_dur_ms))
    if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool):
        try:
            d_f = float(raw_dur)
            d_ms_f = d_f * 1000.0
            if math.isfinite(d_f) and math.isfinite(d_ms_f) and 0.0 < d_f <= 86400.0 * 365:
                dur_ms = int(round(d_ms_f))
        except (TypeError, ValueError, OverflowError):
            pass

    segments: List[TranscriptSegment] = []
    raw_segs = data.get("segments")
    if isinstance(raw_segs, list) and raw_segs:
        for seg in raw_segs:
            if not isinstance(seg, dict):
                continue
            raw_seg_text = seg.get("text")
            if not isinstance(raw_seg_text, str):
                continue
            seg_text = raw_seg_text.strip()
            if not seg_text:
                continue
            s_val = seg.get("start", 0.0)
            e_val = seg.get("end", s_val)
            if isinstance(s_val, bool) or isinstance(e_val, bool):
                continue
            try:
                s_f = float(s_val)
                e_f = float(e_val)
                s_ms_f = s_f * 1000.0
                e_ms_f = e_f * 1000.0
            except (TypeError, ValueError, OverflowError):
                continue
            if not (
                math.isfinite(s_f)
                and math.isfinite(e_f)
                and math.isfinite(s_ms_f)
                and math.isfinite(e_ms_f)
                and abs(s_f) <= 86400.0 * 365
                and abs(e_f) <= 86400.0 * 365
            ):
                continue
            s_ms = max(0, int(round(s_ms_f)))
            e_ms = max(s_ms, int(round(e_ms_f)))
            segments.append(TranscriptSegment(start_ms=s_ms, end_ms=e_ms, text=seg_text))
        if segments:
            dur_ms = max(dur_ms, *(s.end_ms for s in segments))
            if not text:
                text = " ".join(s.text for s in segments)
    if not segments and text:
        segments.append(TranscriptSegment(start_ms=0, end_ms=max(1, dur_ms), text=text))

    return TranscriptResult(
        provider=provider,
        model=model,
        language=lang,
        text=text,
        segments=segments,
        duration_ms=dur_ms,
        cost_usd=cost_usd,
    )


class OpenAICompatAsrProvider:
    """Default `asr_backend`: OpenAI-compatible `/audio/transcriptions` multipart client."""

    name = "openai_compat"
    dev_only = False

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        usd_per_min: float = DEFAULT_ASR_USD_PER_MIN,
        max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        allow_local_http: bool = False,
        transport: Optional[Callable[[urllib.request.Request, float], AsrTransportResponse]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("KNOWFLOW_ASR_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        ).strip()
        raw_base = (
            base_url
            or os.environ.get("KNOWFLOW_ASR_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_ASR_BASE_URL
        ).strip().rstrip("/")
        from urllib.parse import urlparse as _urlparse
        _parsed_base = _urlparse(raw_base)
        if _parsed_base.query or _parsed_base.fragment:
            raise AsrError("ASR_INVALID_ENDPOINT", "ASR base_url must not contain query parameters or fragments.")
        self.base_url = validate_asr_endpoint_url(raw_base, allow_local_http=allow_local_http, resolve_dns=False)
        self.allow_local_http = bool(allow_local_http)
        raw_model = model if model is not None else (os.environ.get("KNOWFLOW_ASR_MODEL") or DEFAULT_ASR_MODEL)
        self.model = _validate_no_control_chars(raw_model, field_name="model")
        if isinstance(usd_per_min, bool) or not math.isfinite(float(usd_per_min)) or float(usd_per_min) < 0.0:
            raise ValueError(f"usd_per_min must be finite and >= 0, got {usd_per_min!r}")
        self.usd_per_min = float(usd_per_min)
        if isinstance(max_upload_mb, bool) or not math.isfinite(float(max_upload_mb)) or float(max_upload_mb) <= 0.0:
            raise ValueError(f"max_upload_mb must be finite and > 0, got {max_upload_mb!r}")
        self.max_upload_mb = min(float(max_upload_mb), HARD_MAX_UPLOAD_MB)
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        self.timeout_s = float(timeout_s)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative int, got {max_retries!r}")
        self.max_retries = max_retries
        self._transport = transport
        self._sleep = sleep_fn or time.sleep

    def _default_transport(
        self, req: urllib.request.Request, timeout_s: float
    ) -> Tuple[int, Dict[str, str], bytes]:
        opener = urllib.request.build_opener(AsrNoRedirectHandler())
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()} if resp.headers else {}
                raw = resp.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise AsrError(
                        "ASR_RESPONSE_TOO_LARGE",
                        f"ASR response body exceeded maximum allowed size ({MAX_RESPONSE_BYTES} bytes).",
                    )
                return int(getattr(resp, "status", 200)), hdrs, raw
        except urllib.error.HTTPError as exc:
            hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            body = exc.read(MAX_ERROR_RESPONSE_BYTES) if hasattr(exc, "read") else b""
            return int(exc.code), hdrs, body

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "zh",
        prod: bool = False,
        cost_guard: Optional[CostGuard] = None,
        telemetry: Optional[TelemetryRecorder] = None,
    ) -> TranscriptResult:
        language = _validate_no_control_chars(language, field_name="language")
        path, _ = _validate_audio_file(Path(audio_path), max_upload_mb=self.max_upload_mb)
        if not self.api_key and not self.allow_local_http:
            raise AsrError(
                "ASR_API_KEY_MISSING",
                "KNOWFLOW_ASR_API_KEY or OPENAI_API_KEY is required for openai_compat ASR backend.",
            )

        endpoint = f"{self.base_url}/audio/transcriptions"
        # Re-validate with DNS resolution before live socket open when using default transport
        if self._transport is None:
            validate_asr_endpoint_url(endpoint, allow_local_http=self.allow_local_http, resolve_dns=True)

        est_dur_ms = estimate_audio_duration_ms(path)
        est_cost = round((max(1000, est_dur_ms) / 60000.0) * self.usd_per_min, 6)
        if cost_guard is not None:
            cost_guard.check_pre_call(
                category="asr",
                operation=f"asr_transcribe:{path.name}",
                estimated_usd=est_cost,
            )

        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        file_bytes = path.read_bytes()
        content_type, body = _build_multipart_body(
            {
                "model": self.model,
                "language": language,
                "response_format": "verbose_json",
            },
            file_field="file",
            filename=path.name,
            file_bytes=file_bytes,
            content_type=mime_type,
        )

        headers = {"Content-Type": content_type}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                raw_resp = (
                    self._transport(req, self.timeout_s)
                    if self._transport is not None
                    else self._default_transport(req, self.timeout_s)
                )
                if len(raw_resp) == 2:
                    status, resp_bytes = raw_resp
                    resp_headers: Mapping[str, str] = {}
                else:
                    status, resp_headers, resp_bytes = raw_resp
            except AsrError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    self._sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise AsrError(
                    "ASR_NETWORK_ERROR",
                    scrub_asr_secret(f"ASR request failed: {exc}", [self.api_key]),
                ) from exc

            if status == 200:
                parsed = _parse_openai_transcription_payload(
                    resp_bytes,
                    fallback_dur_ms=est_dur_ms,
                    fallback_lang=language,
                    provider=self.name,
                    model=self.model,
                    cost_usd=0.0,
                )
                actual_cost = round((max(1000, parsed.duration_ms) / 60000.0) * self.usd_per_min, 6)
                result = TranscriptResult(
                    provider=parsed.provider,
                    model=parsed.model,
                    language=parsed.language,
                    text=parsed.text,
                    segments=parsed.segments,
                    duration_ms=parsed.duration_ms,
                    cost_usd=actual_cost,
                    warnings=list(parsed.warnings),
                )
                if cost_guard is not None:
                    cost_guard.record_actual(
                        category="asr",
                        operation=f"asr_transcribe:{path.name}",
                        provider=self.name,
                        model=self.model,
                        actual_usd=actual_cost,
                        estimated_usd=est_cost,
                        input_units=max(1, int(round(parsed.duration_ms / 1000.0))),
                        unit_type="seconds",
                    )
                if telemetry is not None:
                    telemetry.record_event(
                        "asr_transcribe",
                        {
                            "provider": self.name,
                            "model": self.model,
                            "file": path.name,
                            "duration_ms": parsed.duration_ms,
                            "cost_usd": actual_cost,
                        },
                    )
                return result

            if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                ra = parse_retry_after_seconds(resp_headers)
                delay = ra if ra is not None else min(8.0, 0.5 * (2**attempt))
                self._sleep(delay)
                continue

            snippet = scrub_asr_secret(resp_bytes.decode("utf-8", errors="replace")[:300], [self.api_key])
            raise AsrError(f"ASR_HTTP_{status}", f"ASR endpoint returned HTTP {status}: {snippet}")

        raise AsrError(
            "ASR_RETRY_EXHAUSTED",
            scrub_asr_secret(f"ASR request failed after retries: {last_err}", [self.api_key]),
        )


def is_qwen3_asr_installed() -> bool:
    """Return True if optional local `[asr]` (`qwen_asr`) package is importable without loading torch."""
    return importlib.util.find_spec("qwen_asr") is not None


class Qwen3AsrLocalProvider:
    """Optional local `[asr]` extra (`Qwen3-ASR`) transcription adapter.

    Does not import `torch` or `qwen_asr` unless `transcribe()` is actually invoked.
    """

    name = "qwen3_asr"
    dev_only = False

    def __init__(
        self,
        *,
        model: str = "Qwen/Qwen3-ASR-1.7B",
        max_upload_mb: float = HARD_MAX_UPLOAD_MB,
        runner: Optional[Callable[[Path, str, str], Dict[str, Any]]] = None,
    ) -> None:
        self.model = _validate_no_control_chars(model, field_name="model")
        if isinstance(max_upload_mb, bool) or not math.isfinite(float(max_upload_mb)) or float(max_upload_mb) <= 0.0:
            raise ValueError(f"max_upload_mb must be finite and > 0, got {max_upload_mb!r}")
        self.max_upload_mb = min(float(max_upload_mb), HARD_MAX_UPLOAD_MB)
        self._runner = runner
        self._loaded_model: Any = None
        self._loaded_model_name: Optional[str] = None

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "zh",
        prod: bool = False,
        cost_guard: Optional[CostGuard] = None,
        telemetry: Optional[TelemetryRecorder] = None,
    ) -> TranscriptResult:
        language = _validate_no_control_chars(language, field_name="language")
        path, _ = _validate_audio_file(Path(audio_path), max_upload_mb=self.max_upload_mb)
        est_dur_ms = estimate_audio_duration_ms(path)

        if cost_guard is not None:
            cost_guard.check_pre_call(
                category="asr",
                operation=f"qwen3_asr:{path.name}",
                estimated_usd=0.0,
            )

        if self._runner is not None:
            try:
                raw_dict = self._runner(path, self.model, language)
                raw_bytes = json.dumps(raw_dict, ensure_ascii=False).encode("utf-8")
                result = _parse_openai_transcription_payload(
                    raw_bytes,
                    fallback_dur_ms=est_dur_ms,
                    fallback_lang=language,
                    provider=self.name,
                    model=self.model,
                    cost_usd=0.0,
                )
            except AsrError:
                raise
            except Exception as exc:
                raise AsrError("ASR_QWEN3_RUNTIME_ERROR", f"Local Qwen3-ASR runner failed: {exc}") from exc
        else:
            if not is_qwen3_asr_installed():
                raise AsrError(
                    "ASR_QWEN3_NOT_INSTALLED",
                    "Local qwen3_asr backend requires optional `[asr]` extra. "
                    "Install on a GPU/Apple Silicon node via: pip install -e '.[asr]'",
                )
            try:
                import qwen_asr  # type: ignore[import-not-found]

                if self._loaded_model is None or self._loaded_model_name != self.model:
                    self._loaded_model = qwen_asr.load_model(self.model)
                    self._loaded_model_name = self.model
                out = self._loaded_model.transcribe(str(path), language=language)
                raw_bytes = json.dumps(out, ensure_ascii=False).encode("utf-8")
                result = _parse_openai_transcription_payload(
                    raw_bytes,
                    fallback_dur_ms=est_dur_ms,
                    fallback_lang=language,
                    provider=self.name,
                    model=self.model,
                    cost_usd=0.0,
                )
            except AsrError:
                raise
            except Exception as exc:
                raise AsrError("ASR_QWEN3_RUNTIME_ERROR", f"Local Qwen3-ASR failed: {exc}") from exc

        if cost_guard is not None:
            cost_guard.record_actual(
                category="asr",
                operation=f"qwen3_asr:{path.name}",
                provider=self.name,
                model=self.model,
                actual_usd=0.0,
                estimated_usd=0.0,
                input_units=max(1, int(round(result.duration_ms / 1000.0))),
                unit_type="seconds",
            )
        if telemetry is not None:
            telemetry.record_event(
                "asr_transcribe",
                {"provider": self.name, "model": self.model, "file": path.name, "duration_ms": result.duration_ms, "cost_usd": 0.0},
            )
        return result


class DevStubAsrProvider:
    """Deterministic dev-only ASR stub for offline unit testing (strictly forbidden when `prod=True`)."""

    name = "dev_stub"
    model = "dev-stub-v1"
    dev_only = True

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "zh",
        prod: bool = False,
        cost_guard: Optional[CostGuard] = None,
        telemetry: Optional[TelemetryRecorder] = None,
    ) -> TranscriptResult:
        if prod:
            raise AsrError(
                "DEV_ASR_FORBIDDEN_IN_PROD",
                "DevStubAsrProvider is strictly dev-only and forbidden when --prod is enabled.",
            )
        language = _validate_no_control_chars(language, field_name="language")
        path, _ = _validate_audio_file(Path(audio_path), max_upload_mb=HARD_MAX_UPLOAD_MB)
        dur_ms = max(2000, estimate_audio_duration_ms(path))
        mid = dur_ms // 2
        segs = [
            TranscriptSegment(start_ms=0, end_ms=mid, text=f"离线开发占位转写第一段（{path.stem}）。"),
            TranscriptSegment(start_ms=mid, end_ms=dur_ms, text="本段仅用于离线管线契约测试。"),
        ]
        if cost_guard is not None:
            cost_guard.record_actual(
                category="asr",
                operation=f"dev_stub:{path.name}",
                provider=self.name,
                model=self.model,
                actual_usd=0.0,
                estimated_usd=0.0,
                input_units=max(1, int(round(dur_ms / 1000.0))),
                unit_type="seconds",
            )
        if telemetry is not None:
            telemetry.record_event(
                "asr_transcribe",
                {"provider": self.name, "model": self.model, "file": path.name, "duration_ms": dur_ms, "cost_usd": 0.0},
            )
        return TranscriptResult(
            provider=self.name,
            model=self.model,
            language=language,
            text="".join(s.text for s in segs),
            segments=segs,
            duration_ms=dur_ms,
            cost_usd=0.0,
            warnings=["DEV_STUB_ASR_USED: deterministic dev-only ASR stub."],
        )


def create_asr_transcriber(
    backend_name: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    usd_per_min: float = DEFAULT_ASR_USD_PER_MIN,
    allow_local_http: bool = False,
) -> AsrTranscriptionProvider:
    """Factory creating the configured `asr_backend` (`openai_compat`, `qwen3_asr`, or `dev_stub`)."""
    raw_name = (backend_name or "").strip() or (os.environ.get("KNOWFLOW_ASR_BACKEND") or "").strip() or "openai_compat"
    name = raw_name.lower()
    if name == "openai_compat":
        return OpenAICompatAsrProvider(
            api_key=api_key,
            base_url=base_url,
            model=model,
            usd_per_min=usd_per_min,
            allow_local_http=allow_local_http,
        )
    if name == "qwen3_asr":
        return Qwen3AsrLocalProvider(model=model or "Qwen/Qwen3-ASR-1.7B")
    if name == "dev_stub":
        return DevStubAsrProvider()
    from backend.core.security import build_default_scrubber

    safe_name = build_default_scrubber().scrub_text(raw_name)
    raise AsrError(
        "ASR_UNKNOWN_BACKEND",
        f"Unsupported asr_backend {safe_name!r}; expected one of: openai_compat, qwen3_asr, dev_stub.",
    )
