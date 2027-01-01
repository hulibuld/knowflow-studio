"""Qwen3-ForcedAligner HTTP provider adapter for Stage 5 (`05_timeline_compiled.json`)."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from backend.core.telemetry import CostGuard
from backend.providers.asr.base import (
    AlignerResult,
    AlignerToken,
    AsrError,
    AsrNoRedirectHandler,
    scrub_asr_secret,
    validate_asr_endpoint_url,
)
from backend.providers.llm.openai_compat import parse_retry_after_seconds

# Empty by default so no external endpoint is ever hardcoded; pass --api-url or set QWEN_ALIGNER_API_URL.
DEFAULT_QWEN_ALIGNER_API_URL = ""
DEFAULT_QWEN_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_QWEN_ALIGNER_USD_PER_MIN = 0.002
MAX_ALIGN_AUDIO_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap
MAX_RESPONSE_JSON_BYTES = 32 * 1024 * 1024  # 32 MiB JSON response safety cap
MAX_ERROR_BODY_BYTES = 4096
MAX_RETRY_AFTER_S = 60.0
_NON_RETRYABLE_ASR_CODES = frozenset(
    {
        "ASR_REDIRECT_BLOCKED",
        "ASR_SSRF_BLOCKED",
        "ASR_RESPONSE_TOO_LARGE",
        "ASR_INVALID_ENDPOINT",
        "ASR_INSECURE_HTTP",
    }
)

TransportResponse = Union[Tuple[int, bytes], Tuple[int, Mapping[str, str], bytes]]
TransportFn = Callable[[str, bytes, Dict[str, str], float], TransportResponse]


def _default_http_transport(
    url: str,
    body: bytes,
    headers: Dict[str, str],
    timeout_s: float,
    *,
    allow_local_http: bool = False,
) -> Tuple[int, Dict[str, str], bytes]:
    # Re-validate with fail-closed DNS resolution right before socket open to mitigate DNS rebinding
    validate_asr_endpoint_url(url, allow_local_http=allow_local_http, resolve_dns=True)
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(AsrNoRedirectHandler)
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            chunks: List[bytes] = []
            total = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_RESPONSE_JSON_BYTES:
                    raise AsrError(
                        "ASR_RESPONSE_TOO_LARGE",
                        f"Aligner response exceeded {MAX_RESPONSE_JSON_BYTES} bytes cap.",
                    )
                chunks.append(chunk)
            return status, resp_headers, b"".join(chunks)
    except urllib.error.HTTPError as exc:
        err_bytes = exc.read(MAX_ERROR_BODY_BYTES) if exc.fp is not None else b""
        err_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return int(exc.code), err_headers, err_bytes
    except AsrError:
        raise
    except urllib.error.URLError as exc:
        raise AsrError("ASR_NETWORK_ERROR", f"Aligner network error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise AsrError("ASR_TIMEOUT", f"Aligner request timed out after {timeout_s}s.") from exc


def _validate_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not bool: {value!r}")
    v = float(value)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return v


def _validate_positive_float(name: str, value: float) -> float:
    v = _validate_non_negative_float(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return v


def _estimate_wav_minutes(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate > 0 and frames > 0:
                return max(0.01, (frames / float(rate)) / 60.0)
    except Exception:
        pass
    return 0.5


def _parse_single_token(item: Any, idx: int) -> AlignerToken:
    if not isinstance(item, dict):
        raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] must be an object, got {type(item).__name__}.")
    raw_text = item.get("text")
    if raw_text is None:
        raw_text = item.get("word")
    if not isinstance(raw_text, str):
        raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] missing string 'text'.")

    start_ms: Optional[int] = None
    end_ms: Optional[int] = None

    if "start_ms" in item and "end_ms" in item:
        s_val = item["start_ms"]
        e_val = item["end_ms"]
        if isinstance(s_val, bool) or isinstance(e_val, bool):
            raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] timestamps cannot be booleans.")
        try:
            s_f = float(s_val)
            e_f = float(e_val)
        except (TypeError, ValueError) as exc:
            raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] non-numeric ms timestamps.") from exc
        if not (math.isfinite(s_f) and math.isfinite(e_f)) or abs(s_f) > 1e12 or abs(e_f) > 1e12:
            raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] out-of-range or non-finite ms timestamps.")
        start_ms = max(0, int(round(s_f)))
        end_ms = max(start_ms, int(round(e_f)))
    else:
        s_key = "start_time" if "start_time" in item else ("start" if "start" in item else None)
        e_key = "end_time" if "end_time" in item else ("end" if "end" in item else None)
        if s_key is None or e_key is None:
            raise AsrError(
                "ASR_RESPONSE_INVALID",
                f"Token[{idx}] missing start_ms/end_ms or start_time/end_time.",
            )
        s_val = item[s_key]
        e_val = item[e_key]
        if isinstance(s_val, bool) or isinstance(e_val, bool):
            raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] timestamps cannot be booleans.")
        try:
            s_f = float(s_val)
            e_f = float(e_val)
        except (TypeError, ValueError) as exc:
            raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] non-numeric second timestamps.") from exc
        if not (math.isfinite(s_f) and math.isfinite(e_f)):
            raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] non-finite second timestamps.")
        s_ms_f = s_f * 1000.0
        e_ms_f = e_f * 1000.0
        if not (math.isfinite(s_ms_f) and math.isfinite(e_ms_f)) or abs(s_ms_f) > 1e12 or abs(e_ms_f) > 1e12:
            raise AsrError("ASR_RESPONSE_INVALID", f"Token[{idx}] out-of-range second timestamps.")
        start_ms = max(0, int(round(s_ms_f)))
        end_ms = max(start_ms, int(round(e_ms_f)))

    return AlignerToken(text=raw_text, start_ms=start_ms, end_ms=end_ms)


def parse_aligner_response_tokens(payload: Any) -> List[AlignerToken]:
    """Parse forced-alignment JSON payload into validated `AlignerToken` list."""
    raw_list: Any = None
    if isinstance(payload, list):
        raw_list = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("tokens"), list):
            raw_list = payload["tokens"]
        elif isinstance(payload.get("words"), list):
            raw_list = payload["words"]
        elif isinstance(payload.get("alignment"), list):
            raw_list = payload["alignment"]
        elif isinstance(payload.get("output"), dict):
            out = payload["output"]
            for key in ("tokens", "words", "alignment"):
                if isinstance(out.get(key), list):
                    raw_list = out[key]
                    break
    if not isinstance(raw_list, list):
        raise AsrError(
            "ASR_RESPONSE_INVALID",
            "Aligner JSON response must contain a 'tokens', 'words', or 'alignment' list.",
        )
    tokens = [_parse_single_token(item, idx) for idx, item in enumerate(raw_list)]
    if not tokens:
        raise AsrError("ASR_EMPTY_TOKENS", "Aligner returned an empty token list.")
    return tokens


def _build_multipart_payload(
    *,
    audio_bytes: bytes,
    filename: str,
    align_ref_text: str,
    language: str,
    model: str,
) -> Tuple[bytes, str]:
    boundary = f"----KnowFlowAlignBoundary{uuid.uuid4().hex}"
    base_name = Path(filename).name
    safe_filename = "".join(c for c in base_name if c.isalnum() or c in (".", "_", "-"))
    while ".." in safe_filename:
        safe_filename = safe_filename.replace("..", ".")
    safe_filename = safe_filename.strip(".") or "chapter.wav"
    parts = [
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="align_ref_text"\r\n'
            "Content-Type: text/plain; charset=utf-8\r\n\r\n"
            f"{align_ref_text}\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="language"\r\n'
            "Content-Type: text/plain; charset=utf-8\r\n\r\n"
            f"{language}\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="model"\r\n'
            "Content-Type: text/plain; charset=utf-8\r\n\r\n"
            f"{model}\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="audio"; filename="{safe_filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + audio_bytes
        + b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class Qwen3ForcedAlignerAdapter:
    """HTTP adapter for Qwen3-ForcedAligner (`POST` multipart WAV + `align_ref_text`)."""

    name: str = "qwen3_aligner"

    def __init__(
        self,
        *,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = DEFAULT_QWEN_ALIGNER_MODEL,
        usd_per_min: float = DEFAULT_QWEN_ALIGNER_USD_PER_MIN,
        cost_guard: Optional[CostGuard] = None,
        allow_local_http: bool = False,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        backoff_s: float = 0.5,
        transport: Optional[TransportFn] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        raw_url = (
            api_url
            if api_url is not None
            else (
                os.environ.get("QWEN_ALIGNER_API_URL")
                or os.environ.get("ALIGNER_API_URL")
                or DEFAULT_QWEN_ALIGNER_API_URL
            )
        )
        self.api_url = (raw_url or "").strip()
        self.allow_local_http = bool(allow_local_http)
        if self.api_url:
            self.api_url = validate_asr_endpoint_url(
                self.api_url, allow_local_http=self.allow_local_http
            )

        raw_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("QWEN_ALIGNER_API_KEY")
                or os.environ.get("ALIGNER_BEARER_TOKEN")
                or ""
            )
        )
        self.api_key = (raw_key or "").strip()
        self.model = (model or DEFAULT_QWEN_ALIGNER_MODEL).strip() or DEFAULT_QWEN_ALIGNER_MODEL
        self.usd_per_min = _validate_non_negative_float("usd_per_min", usd_per_min)
        self.cost_guard = cost_guard
        self.timeout_s = _validate_positive_float("timeout_s", timeout_s)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be int >= 0, got {max_retries!r}")
        self.max_retries = min(max_retries, 5)
        self.backoff_s = _validate_non_negative_float("backoff_s", backoff_s)
        self._sleep_fn: Callable[[float], None] = sleep_fn
        self._transport: TransportFn = transport or self._default_urllib_transport

    def _default_urllib_transport(
        self,
        url: str,
        body: bytes,
        headers: Dict[str, str],
        timeout_s: float,
    ) -> TransportResponse:
        return _default_http_transport(
            url,
            body,
            headers,
            timeout_s,
            allow_local_http=self.allow_local_http,
        )

    def align_chapter(
        self,
        wav_path: Path,
        align_ref_text: str,
        *,
        language: str = "zh",
        prod: bool = False,
    ) -> AlignerResult:
        del prod  # Production allowed for Qwen3-ForcedAligner
        if not self.api_url:
            raise AsrError(
                "ASR_ENDPOINT_MISSING",
                "QWEN_ALIGNER_API_URL (or --api-url) is required for qwen3_aligner.",
            )
        validated_url = validate_asr_endpoint_url(
            self.api_url, allow_local_http=self.allow_local_http
        )
        if not (align_ref_text or "").strip():
            raise AsrError("ASR_EMPTY_REF_TEXT", "align_ref_text must not be empty.")

        wav_p = Path(wav_path)
        if not wav_p.is_file():
            raise AsrError("ASR_AUDIO_MISSING", f"Audio file not found: {wav_p.name}")
        size_bytes = wav_p.stat().st_size
        if size_bytes <= 0:
            raise AsrError("ASR_AUDIO_EMPTY", f"Audio file is empty: {wav_p.name}")
        if size_bytes > MAX_ALIGN_AUDIO_BYTES:
            raise AsrError(
                "ASR_AUDIO_TOO_LARGE",
                f"Audio file {wav_p.name} ({size_bytes} bytes) exceeds {MAX_ALIGN_AUDIO_BYTES} byte cap.",
            )

        est_minutes = _estimate_wav_minutes(wav_p)
        est_cost = round(est_minutes * self.usd_per_min, 6)
        if self.cost_guard is not None:
            self.cost_guard.check_pre_call(
                category="asr",
                operation="align_chapter",
                estimated_usd=est_cost,
            )

        audio_bytes = wav_p.read_bytes()
        body, content_type = _build_multipart_payload(
            audio_bytes=audio_bytes,
            filename=wav_p.name,
            align_ref_text=align_ref_text,
            language=language,
            model=self.model,
        )
        headers: Dict[str, str] = {"Content-Type": content_type}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        secrets = (self.api_key,) if self.api_key else ()
        last_err: Optional[AsrError] = None

        for attempt in range(self.max_retries + 1):
            try:
                raw_resp = self._transport(validated_url, body, headers, self.timeout_s)
            except AsrError as exc:
                scrubbed = scrub_asr_secret(exc.message, secrets)
                last_err = AsrError(exc.code, scrubbed)
                if exc.code in _NON_RETRYABLE_ASR_CODES or attempt >= self.max_retries:
                    raise last_err from exc
                if self.backoff_s > 0:
                    self._sleep_fn(self.backoff_s * (2**attempt))
                continue
            except Exception as exc:
                scrubbed = scrub_asr_secret(str(exc), secrets)
                last_err = AsrError("ASR_TRANSPORT_ERROR", f"Aligner transport error: {scrubbed}")
                if attempt < self.max_retries:
                    if self.backoff_s > 0:
                        self._sleep_fn(self.backoff_s * (2**attempt))
                    continue
                raise last_err from exc

            if len(raw_resp) == 2:
                status, resp_bytes = raw_resp
                resp_headers: Mapping[str, str] = {}
            else:
                status, resp_headers, resp_bytes = raw_resp

            if len(resp_bytes) > MAX_RESPONSE_JSON_BYTES:
                raise AsrError(
                    "ASR_RESPONSE_TOO_LARGE",
                    f"Aligner response exceeded {MAX_RESPONSE_JSON_BYTES} bytes cap.",
                )

            if 200 <= status < 300:
                try:
                    payload = json.loads(resp_bytes.decode("utf-8"))
                except Exception as exc:
                    raise AsrError(
                        "ASR_RESPONSE_INVALID",
                        f"Aligner returned non-JSON payload: {exc}",
                    ) from exc
                tokens = parse_aligner_response_tokens(payload)
                if self.cost_guard is not None:
                    self.cost_guard.record_actual(
                        category="asr",
                        operation="align_chapter",
                        provider=self.name,
                        model=self.model,
                        actual_usd=est_cost,
                        estimated_usd=est_cost,
                        input_units=max(1, int(round(est_minutes * 60))),
                        unit_type="audio_seconds",
                    )
                return AlignerResult(
                    provider=self.name,
                    model=self.model,
                    tokens=tokens,
                    cost_usd=est_cost,
                    warnings=[],
                )

            snippet = scrub_asr_secret(
                resp_bytes.decode("utf-8", errors="replace")[:400].strip(),
                secrets,
            )
            retryable = status == 429 or (500 <= status <= 599)
            last_err = AsrError(
                "ASR_HTTP_ERROR",
                f"Aligner HTTP {status}: {snippet or 'empty error body'}",
            )
            if retryable and attempt < self.max_retries:
                retry_after = parse_retry_after_seconds(resp_headers, max_retry_after_s=MAX_RETRY_AFTER_S)
                if retry_after is not None:
                    self._sleep_fn(min(MAX_RETRY_AFTER_S, max(0.0, retry_after)))
                elif self.backoff_s > 0:
                    self._sleep_fn(self.backoff_s * (2**attempt))
                continue
            raise last_err

        assert last_err is not None
        raise last_err
