"""Fish Audio TTS provider (`FishAudioAdapter`) with S0-1 phoneme/homophone support and CostGuard."""

from __future__ import annotations

import base64
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Tuple, Union

from backend.core.security import Scrubber, build_default_scrubber
from backend.core.telemetry import CostGuard
from backend.providers.llm.openai_compat import parse_retry_after_seconds
from backend.schemas.script import CompiledChapterScriptSchema

from .base import (
    NoRedirectHandler,
    PronStrategy,
    TtsError,
    TtsProvider,
    TtsResult,
    build_chapter_tts_text,
    validate_tts_endpoint_url,
)

DEFAULT_FISH_API_URL = "https://api.fish.audio/v1/tts"
DEFAULT_FISH_MODEL = "s1"
DEFAULT_USD_PER_1M_BYTES = 15.0
MAX_REF_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MiB
MAX_RESPONSE_AUDIO_BYTES = 100 * 1024 * 1024  # 100 MiB

TransportResponse = Union[Tuple[int, bytes], Tuple[int, Mapping[str, str], bytes]]
TransportFn = Callable[[str, Dict[str, str], bytes, float], TransportResponse]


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


class FishAudioAdapter(TtsProvider):
    """Production Fish Audio TTS adapter supporting S0-1 phoneme tags and homophone fallback."""

    name = "fish_audio"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        api_url: str = DEFAULT_FISH_API_URL,
        model: str = DEFAULT_FISH_MODEL,
        pron_strategy: Literal["phoneme", "homophone"] = "phoneme",
        usd_per_1m_bytes: float = DEFAULT_USD_PER_1M_BYTES,
        cost_guard: Optional[CostGuard] = None,
        scrubber: Optional[Scrubber] = None,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        allow_local_http: bool = False,
        resolve_dns: bool = False,
        transport_fn: Optional[TransportFn] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if pron_strategy not in ("phoneme", "homophone"):
            raise TtsError(
                "TTS_INVALID_PRON_STRATEGY",
                f"FishAudioAdapter supports 'phoneme' or 'homophone', got {pron_strategy!r}",
            )
        self.api_url = validate_tts_endpoint_url(
            api_url,
            allow_local_http=allow_local_http,
            resolve_dns=resolve_dns,
        )
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("FISH_API_KEY") or os.environ.get("FISH_AUDIO_API_KEY") or "")
        ).strip()
        self.model = str(model).strip() or DEFAULT_FISH_MODEL
        self.default_pron_strategy: PronStrategy = pron_strategy
        self.usd_per_1m_bytes = _validate_non_negative_float("usd_per_1m_bytes", usd_per_1m_bytes)
        self.cost_guard = cost_guard
        self.scrubber = scrubber or build_default_scrubber(
            extra_secrets=[self.api_key] if self.api_key else None
        )
        if self.api_key:
            self.scrubber.register_secret(self.api_key)
        self.timeout_s = _validate_positive_float("timeout_s", timeout_s)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be int >= 0, got {max_retries!r}")
        self.max_retries = min(max_retries, 5)
        self.allow_local_http = allow_local_http
        self.resolve_dns = resolve_dns
        self._transport_fn = transport_fn or self._default_urllib_transport
        self._sleep_fn = sleep_fn

    def estimate_cost_usd(self, text: str) -> float:
        utf8_len = len(text.encode("utf-8"))
        return (utf8_len * self.usd_per_1m_bytes) / 1_000_000.0

    def _default_urllib_transport(
        self,
        url: str,
        headers: Dict[str, str],
        body: bytes,
        timeout_s: float,
    ) -> TransportResponse:
        # Re-validate with DNS resolution right before live socket open to mitigate DNS rebinding
        validate_tts_endpoint_url(
            url,
            allow_local_http=self.allow_local_http,
            resolve_dns=True,
        )
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener(NoRedirectHandler)
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                status = int(getattr(resp, "status", 200))
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                chunks = []
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_RESPONSE_AUDIO_BYTES:
                        raise TtsError(
                            "TTS_RESPONSE_TOO_LARGE",
                            f"TTS response exceeded {MAX_RESPONSE_AUDIO_BYTES} bytes cap.",
                        )
                    chunks.append(chunk)
                return status, resp_headers, b"".join(chunks)
        except urllib.error.HTTPError as exc:
            err_body = exc.read(4096) if exc.fp else b""
            err_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
            return int(exc.code), err_headers, err_body
        except TtsError:
            raise
        except Exception as exc:
            msg = f"Fish Audio request failed: {exc}"
            if self.api_key:
                msg = msg.replace(self.api_key, "[REDACTED_SECRET]")
            raise TtsError(
                "TTS_NETWORK_ERROR",
                self.scrubber.scrub_text(msg),
            ) from exc

    def _load_ref_audio_b64(self, ref_audio_path: Path) -> str:
        p = Path(ref_audio_path)
        if not p.exists() or not p.is_file():
            raise TtsError("TTS_REF_AUDIO_MISSING", f"Reference audio not found: {p.name}")
        size = p.stat().st_size
        if size <= 0:
            raise TtsError("TTS_REF_AUDIO_EMPTY", f"Reference audio file is empty: {p.name}")
        if size > MAX_REF_AUDIO_BYTES:
            raise TtsError(
                "TTS_REF_AUDIO_TOO_LARGE",
                f"Reference audio exceeds {MAX_REF_AUDIO_BYTES} bytes cap.",
            )
        return base64.b64encode(p.read_bytes()).decode("ascii")

    def synthesize_chapter(
        self,
        chapter: CompiledChapterScriptSchema,
        *,
        voice_id: str,
        prod: bool = False,
        pron_strategy: Optional[PronStrategy] = None,
        ref_audio_path: Optional[Path] = None,
        ref_text: Optional[str] = None,
    ) -> TtsResult:
        del prod  # Fish Audio is allowed in both preview and prod modes
        if not self.api_key:
            raise TtsError(
                "TTS_API_KEY_MISSING",
                "FISH_API_KEY (or FISH_AUDIO_API_KEY) is required for FishAudioAdapter.",
            )
        vid = str(voice_id or "").strip()
        if not vid and ref_audio_path is None:
            raise TtsError(
                "TTS_VOICE_ID_MISSING",
                "FishAudioAdapter requires either a non-empty voice_id or ref_audio_path.",
            )
        if vid:
            self.scrubber.register_voice_id(vid)

        strategy: PronStrategy = pron_strategy or self.default_pron_strategy
        if strategy not in ("phoneme", "homophone"):
            raise TtsError(
                "TTS_INVALID_PRON_STRATEGY",
                f"FishAudioAdapter supports 'phoneme' or 'homophone', got {strategy!r}",
            )

        synthesized_text, warnings = build_chapter_tts_text(chapter, pron_strategy=strategy)
        utf8_bytes = len(synthesized_text.encode("utf-8"))
        est_cost = self.estimate_cost_usd(synthesized_text)

        if self.cost_guard is not None:
            self.cost_guard.check_pre_call(
                category="tts",
                operation=f"s4_voice_{chapter.chapter_id}",
                estimated_usd=est_cost,
            )

        payload: Dict[str, Any] = {
            "text": synthesized_text,
            "format": "wav",
            "normalize": False,  # Stage 2 TN already normalized spoken text
            "latency": "normal",
        }
        if vid:
            payload["reference_id"] = vid
        if ref_audio_path is not None:
            payload["references"] = [
                {
                    "audio": self._load_ref_audio_b64(ref_audio_path),
                    "text": (ref_text or "").strip(),
                }
            ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "model": self.model,
            "Accept": "audio/wav, application/octet-stream",
        }
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_err: Optional[TtsError] = None
        for attempt in range(self.max_retries + 1):
            raw_resp = self._transport_fn(self.api_url, headers, body_bytes, self.timeout_s)
            if len(raw_resp) == 2:
                status, resp_bytes = raw_resp
                resp_headers: Mapping[str, str] = {}
            else:
                status, resp_headers, resp_bytes = raw_resp

            if 200 <= status < 300:
                if not resp_bytes:
                    raise TtsError(
                        "TTS_EMPTY_AUDIO",
                        f"Fish Audio returned empty audio body for chapter {chapter.chapter_id}.",
                    )
                if len(resp_bytes) > MAX_RESPONSE_AUDIO_BYTES:
                    raise TtsError(
                        "TTS_RESPONSE_TOO_LARGE",
                        f"Fish Audio response exceeded {MAX_RESPONSE_AUDIO_BYTES} bytes cap.",
                    )
                if self.cost_guard is not None:
                    self.cost_guard.record_actual(
                        category="tts",
                        operation=f"s4_voice_{chapter.chapter_id}",
                        provider=self.name,
                        model=self.model,
                        actual_usd=est_cost,
                        estimated_usd=est_cost,
                        input_units=utf8_bytes,
                        output_units=len(resp_bytes),
                        unit_type="utf8_bytes",
                    )
                return TtsResult(
                    provider=self.name,
                    model=self.model,
                    voice_id=vid or "ref_audio_clone",
                    audio_bytes=resp_bytes,
                    audio_format="wav",
                    synthesized_text=synthesized_text,
                    pron_strategy_used=strategy,
                    cost_usd=est_cost,
                    warnings=warnings,
                )

            raw_snip = resp_bytes[:512].decode("utf-8", errors="replace")
            if self.api_key:
                raw_snip = raw_snip.replace(self.api_key, "[REDACTED_SECRET]")
            snippet = self.scrubber.scrub_text(raw_snip)
            last_err = TtsError(
                "TTS_HTTP_ERROR",
                f"Fish Audio HTTP {status} for chapter {chapter.chapter_id}: {snippet}",
            )
            retryable = status in (429, 500, 502, 503, 504)
            if not retryable or attempt >= self.max_retries:
                raise last_err

            retry_after = parse_retry_after_seconds(resp_headers)
            delay = (
                retry_after
                if retry_after is not None
                else min(10.0, (0.5 * (2**attempt)) + random.uniform(0.0, 0.25))
            )
            self._sleep_fn(delay)

        assert last_err is not None
        raise last_err
