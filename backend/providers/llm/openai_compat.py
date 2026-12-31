"""OpenAI-compatible LLM client with CostGuard circuit breaker and Scrubber redaction."""

from __future__ import annotations

import email.utils
import json
import math
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from backend.core.security import Scrubber, build_default_scrubber
from backend.core.telemetry import CostCategory, CostGuard

DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"

TransportResponse = Union[Tuple[int, bytes], Tuple[int, Mapping[str, str], bytes]]


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1M input/output tokens for pre-call estimation & post-call accounting."""

    input_per_1m_usd: float = 0.50
    output_per_1m_usd: float = 1.50

    def __post_init__(self) -> None:
        if isinstance(self.input_per_1m_usd, bool) or not math.isfinite(self.input_per_1m_usd) or self.input_per_1m_usd < 0:
            raise ValueError(f"input_per_1m_usd must be finite and >= 0, got {self.input_per_1m_usd!r}")
        if isinstance(self.output_per_1m_usd, bool) or not math.isfinite(self.output_per_1m_usd) or self.output_per_1m_usd < 0:
            raise ValueError(f"output_per_1m_usd must be finite and >= 0, got {self.output_per_1m_usd!r}")


@dataclass(frozen=True)
class ChatCompletionResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    raw_finish_reason: Optional[str] = None


def estimate_chat_cost_usd(
    messages: List[Dict[str, Any]],
    *,
    max_output_tokens: int,
    pricing: ModelPricing,
) -> float:
    """Conservative pre-call token/cost estimate (~1.2 tokens/char for CJK-heavy prompts)."""
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    est_in_tokens = max(1, math.ceil(total_chars * 1.2))
    est_out_tokens = max(1, int(max_output_tokens))
    return (
        est_in_tokens * pricing.input_per_1m_usd + est_out_tokens * pricing.output_per_1m_usd
    ) / 1_000_000.0


def compute_actual_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    pricing: ModelPricing,
) -> float:
    return (
        max(0, prompt_tokens) * pricing.input_per_1m_usd
        + max(0, completion_tokens) * pricing.output_per_1m_usd
    ) / 1_000_000.0


def parse_retry_after_seconds(
    headers: Mapping[str, str],
    *,
    max_retry_after_s: float = 30.0,
) -> Optional[float]:
    """Parse HTTP `Retry-After` (delta-seconds or HTTP-date), clamped to `[0, max_retry_after_s]`."""
    raw: Optional[str] = None
    for k, v in headers.items():
        if str(k).lower() == "retry-after":
            raw = str(v).strip()
            break
    if not raw:
        return None
    try:
        secs = float(raw)
        if math.isfinite(secs):
            return max(0.0, min(max_retry_after_s, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if math.isfinite(delta):
            return max(0.0, min(max_retry_after_s, delta))
    except Exception:
        return None
    return None


class OpenAICompatClient:
    """Minimal zero-dependency OpenAI-compatible `/chat/completions` client."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o-mini",
        pricing: Optional[ModelPricing] = None,
        cost_guard: Optional[CostGuard] = None,
        scrubber: Optional[Scrubber] = None,
        timeout_s: float = 90.0,
        max_retries: int = 2,
        backoff_base_s: float = 1.0,
        max_backoff_s: float = 16.0,
        max_retry_after_s: float = 30.0,
        allow_empty_api_key: bool = False,
        transport: Optional[Callable[[urllib.request.Request, float], TransportResponse]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else (os.environ.get("OPENAI_API_KEY") or "")).strip()
        self.scrubber = scrubber or build_default_scrubber(extra_secrets=[self.api_key] if self.api_key else None)
        if self.api_key:
            self.scrubber.register_secret(self.api_key)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE).rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError(f"Invalid OpenAI-compatible base_url: {self.scrubber.scrub_text(self.base_url)!r}")
        self._is_loopback = (parsed.hostname or "").lower() in ("localhost", "127.0.0.1", "::1")
        self.allow_empty_api_key = bool(allow_empty_api_key) or self._is_loopback
        self.model = model
        self.pricing = pricing or ModelPricing()
        self.cost_guard = cost_guard or CostGuard(max_cost_usd=None)
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self.max_backoff_s = max(0.0, float(max_backoff_s))
        self.max_retry_after_s = max(0.0, float(max_retry_after_s))
        self._transport = transport
        self._sleep = sleep_fn or time.sleep

    def _default_transport(
        self, req: urllib.request.Request, timeout_s: float
    ) -> Tuple[int, Dict[str, str], bytes]:
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()} if resp.headers else {}
                return int(getattr(resp, "status", 200)), hdrs, resp.read()
        except urllib.error.HTTPError as exc:
            hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return int(exc.code), hdrs, exc.read()

    def _compute_backoff_s(self, attempt: int, headers: Optional[Mapping[str, str]] = None) -> float:
        if headers:
            retry_after = parse_retry_after_seconds(headers, max_retry_after_s=self.max_retry_after_s)
            if retry_after is not None:
                return retry_after
        base = min(self.max_backoff_s, self.backoff_base_s * (2**attempt))
        return base * random.uniform(0.85, 1.15)

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        operation: str = "chat_completion",
        category: CostCategory = "llm",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> ChatCompletionResult:
        if not self.api_key and not self.allow_empty_api_key:
            raise RuntimeError("Missing OPENAI_API_KEY for OpenAICompatClient.")
        if not messages:
            raise ValueError("messages must not be empty.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")
        if isinstance(temperature, bool) or not math.isfinite(float(temperature)):
            raise ValueError(f"temperature must be finite, got {temperature!r}")

        est_usd = estimate_chat_cost_usd(messages, max_output_tokens=max_tokens, pricing=self.pricing)
        self.cost_guard.check_pre_call(
            category=category,
            operation=operation,
            estimated_usd=est_usd,
        )

        endpoint = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        transport_fn = self._transport or self._default_transport
        last_err: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_resp = transport_fn(req, self.timeout_s)
                if len(raw_resp) == 3:
                    status, resp_headers, raw_body = raw_resp
                else:
                    status, raw_body = raw_resp
                    resp_headers = {}
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                last_err = self.scrubber.scrub_text(f"Network error: {reason}")
                if attempt < self.max_retries:
                    self._sleep(self._compute_backoff_s(attempt))
                    continue
                raise RuntimeError(f"OpenAI-compat request failed: {last_err}") from None

            if status == 200:
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                    choice = data["choices"][0]
                    raw_content = choice["message"]["content"]
                    if raw_content is None:
                        raise ValueError("choice.message.content is null")
                    content = str(raw_content)
                    finish_reason = choice.get("finish_reason")
                    usage = data.get("usage") or {}
                    raw_p = usage.get("prompt_tokens")
                    raw_c = usage.get("completion_tokens")
                    raw_t = usage.get("total_tokens")
                    if any(isinstance(x, bool) for x in (raw_p, raw_c, raw_t)):
                        raise ValueError("boolean token count in usage")
                    p_toks = int(raw_p or 0)
                    c_toks = int(raw_c or 0)
                    t_toks = int(raw_t if raw_t is not None else (p_toks + c_toks))
                    if p_toks < 0 or c_toks < 0 or t_toks < 0:
                        raise ValueError("negative token count in usage")
                except Exception as exc:
                    safe_exc = self.scrubber.scrub_text(str(exc))
                    raise RuntimeError(f"Malformed OpenAI-compat response JSON: {safe_exc}") from None

                actual_usd = (
                    compute_actual_cost_usd(p_toks, c_toks, pricing=self.pricing)
                    if (p_toks > 0 or c_toks > 0)
                    else est_usd
                )
                self.cost_guard.record_actual(
                    category=category,
                    operation=operation,
                    provider="openai_compat",
                    model=self.model,
                    actual_usd=actual_usd,
                    estimated_usd=est_usd,
                    input_units=p_toks,
                    output_units=c_toks,
                    unit_type="tokens",
                )
                return ChatCompletionResult(
                    content=content,
                    model=str(data.get("model", self.model)),
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    total_tokens=t_toks,
                    cost_usd=round(actual_usd, 6),
                    raw_finish_reason=str(finish_reason) if finish_reason is not None else None,
                )

            safe_body = self.scrubber.scrub_text(raw_body.decode("utf-8", errors="replace"))[:400]
            last_err = f"HTTP {status}: {safe_body}"
            if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                self._sleep(self._compute_backoff_s(attempt, resp_headers if status == 429 else None))
                continue
            raise RuntimeError(f"OpenAI-compat request failed: {last_err}")

        raise RuntimeError(f"OpenAI-compat request failed after retries: {last_err}")
