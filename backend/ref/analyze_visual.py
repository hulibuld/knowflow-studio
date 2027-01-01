"""M2-3 Selected Video VLM Visual Rhythm & Editing Analyzer (`knowflow ref analyze-visual <local.mp4>`).

Workflow (popular-science video adapted, zero OpenCV / zero PySceneDetect):
1. Fail-fast validate video path, numeric bounds, optional transcript/manifest,
   output paths, `--prod` / VLM credentials, and Vision capability probe BEFORE
   extracting frames or incurring VLM costs.
2. Sample frames via host FFmpeg: primary uniform sampling every 2-3s (hard cap
   `<= 60` frames, long edge `<= 768px`) + auxiliary FFmpeg `scdet` scene-change
   frames merged within the 60-frame budget.
3. Combine sampled frames with optional ASR semantic segments (`transcript.json`)
   and run VLM analysis under `--max-cost-usd` (`CostGuard`, category `"vlm"`).
4. Emit Stage-2-compatible `visual_rhythm.yaml` preserving BOTH raw
   `estimated_visual_change_s` and `clamped_visual_change_s = max(3.5, raw)`
   (emitting `RHYTHM_CLAMPED_TO_FLOOR` when clamped, and omitting the derived
   `effective_visual_change_s` key so Stage-2 `--style-profile` loads cleanly
   with zero `DERIVED_FIELD_IGNORED` warnings), plus `visual_analysis.json`.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

from backend.core.lock import JobLock, JobLockTimeoutError
from backend.core.security import build_default_scrubber
from backend.core.storage import atomic_write_json, atomic_write_text
from backend.core.telemetry import CostBudgetExceededError, CostGuard, TelemetryRecorder
from backend.providers.asr.transcribe import (
    _validate_no_control_chars,
    parse_retry_after_seconds,
    validate_asr_endpoint_url,
)
from backend.providers.llm.openai_compat import DEFAULT_OPENAI_BASE, ModelPricing
from backend.ref.analyze_account import (
    _dump_writing_style_yaml,
    _sanitize_single_line,
)
from backend.ref.manifest import (
    _UNSET,
    RefManifestError,
    _check_path_and_ancestors_not_symlink,
    classify_media_kind,
    load_import_manifest,
    mark_item_status,
)
from backend.schemas.common import MIN_VISUAL_CHANGE_S

DEFAULT_SAMPLE_INTERVAL_S = 2.5
DEFAULT_MAX_FRAMES = 60
HARD_MAX_FRAMES = 60
DEFAULT_MAX_LONG_EDGE = 768
HARD_MAX_LONG_EDGE = 768
DEFAULT_SCDET_THRESHOLD = 12.0
DEFAULT_SCDET_MIN_GAP_S = 0.8
MAX_TRANSCRIPT_JSON_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_VLM_RESPONSE_BYTES = 32 * 1024 * 1024  # 32 MiB
MAX_VLM_ERROR_BYTES = 65_536  # 64 KiB
DEFAULT_VLM_MODEL = "gpt-4o-mini"
DEFAULT_TOKENS_PER_FRAME = 512

# Valid 1x1 transparent PNG (67 bytes) for lightweight Vision capability probe
_TINY_1X1_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

_SCDET_LINE_RE = re.compile(
    r"lavfi\.scd\.score:\s*([0-9]+(?:\.[0-9]+)?).*?lavfi\.scd\.time:\s*([0-9]+(?:\.[0-9]+)?)"
)
_SCDET_TIME_ONLY_RE = re.compile(r"lavfi\.scd\.time:\s*([0-9]+(?:\.[0-9]+)?)")
_SCDET_SCORE_ONLY_RE = re.compile(r"lavfi\.scd\.score:\s*([0-9]+(?:\.[0-9]+)?)")
_SAFE_PROFILE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

VlmTransportResponse = Union[Tuple[int, bytes], Tuple[int, Mapping[str, str], bytes]]


class RefVisualError(RuntimeError):
    """Structured error for M2-3 visual rhythm extraction & VLM analysis."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _try_rel_posix(path: Path, root: Path) -> Optional[str]:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def _require_finite_float(
    name: str,
    value: Any,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RefVisualError("REF_INVALID_ARGUMENT", f"{name} must be numeric, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise RefVisualError("REF_INVALID_ARGUMENT", f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (strict_min and val <= min_val) or (not strict_min and val < min_val):
            op = ">" if strict_min else ">="
            raise RefVisualError("REF_INVALID_ARGUMENT", f"{name} must be {op} {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise RefVisualError("REF_INVALID_ARGUMENT", f"{name} must be <= {max_val}, got {val}")
    return val


def _require_bounded_int(name: str, value: Any, *, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RefVisualError("REF_INVALID_ARGUMENT", f"{name} must be int, got {value!r}")
    if value < min_val or value > max_val:
        raise RefVisualError(
            "REF_INVALID_ARGUMENT",
            f"{name} must be in [{min_val}, {max_val}], got {value}",
        )
    return value


@dataclass(frozen=True)
class SampledFrame:
    """Single downscaled frame extracted via host FFmpeg."""

    index: int
    timestamp_s: float
    source: str  # "uniform" | "scdet"
    path: Path
    scdet_score: Optional[float] = None


@dataclass(frozen=True)
class VisionProbeResult:
    """Outcome of pre-flight Vision capability probe."""

    supported: bool
    provider: str
    model: str
    reason: str = ""
    cost_usd: float = 0.0


@dataclass(frozen=True)
class VisualVlmOutput:
    """Structured VLM analysis returned by a VisualAnalysisClient."""

    estimated_visual_change_s: float
    dominant_shot_types: List[str] = field(default_factory=list)
    camera_motion_style: str = "mostly_static_slides"
    color_palette_hint: str = "neutral_editorial"
    recommended_primitives: List[str] = field(default_factory=list)
    pacing_notes: str = ""
    provider: str = "unknown"
    model: str = "unknown"
    cost_usd: float = 0.0
    warnings: List[str] = field(default_factory=list)


class VisualAnalysisClient(Protocol):
    """Protocol for VLM backends used by `analyze_visual_video`."""

    provider_name: str
    model: str
    dev_only: bool

    def probe_vision(
        self,
        *,
        cost_guard: Optional[CostGuard] = None,
    ) -> VisionProbeResult: ...

    def analyze_frames(
        self,
        frames: Sequence[SampledFrame],
        *,
        duration_s: float,
        scdet_events: Sequence[Tuple[float, float]],
        transcript_segments: Sequence[Dict[str, Any]],
        cost_guard: Optional[CostGuard] = None,
    ) -> VisualVlmOutput: ...


class _VlmNoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP 3xx redirects to prevent SSRF/header-leakage bypasses."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise RefVisualError(
            "VLM_REDIRECT_FORBIDDEN",
            f"HTTP {code} redirect blocked for VLM endpoint security.",
        )


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"\A```[A-Za-z0-9_-]*\s*\r?\n?", "", txt)
        txt = re.sub(r"\r?\n?```\s*\Z", "", txt)
    return txt.strip()


def _parse_vlm_json_payload(raw_text: str) -> Dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        # Scan for the first valid JSON object using JSONDecoder.raw_decode()
        decoder = json.JSONDecoder()
        obj = None
        pos = 0
        last_err: Optional[Exception] = None
        while True:
            idx = cleaned.find("{", pos)
            if idx == -1:
                break
            try:
                candidate, _ = decoder.raw_decode(cleaned, idx)
                if isinstance(candidate, dict):
                    obj = candidate
                    break
            except json.JSONDecodeError as exc:
                last_err = exc
            pos = idx + 1
        if obj is None:
            if last_err is not None:
                raise RefVisualError("VLM_RESPONSE_INVALID_JSON", f"VLM returned invalid JSON: {last_err}") from last_err
            raise RefVisualError("VLM_RESPONSE_INVALID_JSON", "VLM response did not contain a JSON object.")
    if not isinstance(obj, dict):
        raise RefVisualError("VLM_RESPONSE_INVALID_JSON", f"VLM JSON root must be object, got {type(obj).__name__}")
    return obj


class OpenAICompatVisionClient:
    """OpenAI-compatible multimodal `/chat/completions` VLM client with SSRF, OOM & CostGuard protection."""

    provider_name = "openai_compat_vlm"
    dev_only = False

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        pricing: Optional[ModelPricing] = None,
        timeout_s: float = 90.0,
        max_retries: int = 2,
        allow_local_http: bool = False,
        transport: Optional[Callable[[urllib.request.Request, float], VlmTransportResponse]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        raw_key_unstripped = (
            api_key
            if api_key is not None
            else (os.environ.get("KNOWFLOW_VLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        )
        if not isinstance(raw_key_unstripped, str):
            raise RefVisualError("REF_INVALID_ARGUMENT", "api_key must be a string.")
        try:
            self.api_key = _validate_no_control_chars(
                raw_key_unstripped.strip(" "),
                field_name="api_key",
                allow_empty=True,
            )
        except Exception as exc:
            raise RefVisualError("REF_INVALID_ARGUMENT", str(exc)) from exc

        raw_base_val = (
            base_url
            if base_url is not None
            else (os.environ.get("KNOWFLOW_VLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE)
        )
        if not isinstance(raw_base_val, str):
            raise RefVisualError("REF_INVALID_ARGUMENT", "base_url must be a string.")
        raw_base = raw_base_val.strip(" ").rstrip("/")
        try:
            raw_base = _validate_no_control_chars(raw_base, field_name="base_url", allow_empty=False)
        except Exception as exc:
            raise RefVisualError("VLM_UNSAFE_ENDPOINT", str(exc)) from exc
        raw_model_val = (
            model
            if model is not None
            else (os.environ.get("KNOWFLOW_VLM_MODEL") or DEFAULT_VLM_MODEL)
        )
        if not isinstance(raw_model_val, str):
            raise RefVisualError("REF_INVALID_ARGUMENT", "model must be a string.")
        raw_model = raw_model_val.strip(" ")
        try:
            self.model = _validate_no_control_chars(raw_model, field_name="model", allow_empty=False)
        except Exception as exc:
            raise RefVisualError("REF_INVALID_ARGUMENT", str(exc)) from exc

        parsed = urllib.parse.urlparse(raw_base)
        if parsed.query or parsed.fragment:
            raise RefVisualError(
                "VLM_UNSAFE_ENDPOINT",
                "VLM base_url must not contain query parameters or fragments.",
            )
        self._is_loopback = (parsed.hostname or "").lower().rstrip(".") in ("localhost", "127.0.0.1", "::1")
        self.allow_local_http = bool(allow_local_http)
        try:
            raw_base = validate_asr_endpoint_url(
                raw_base,
                allow_local_http=self.allow_local_http,
                resolve_dns=False,
            )
        except Exception as exc:
            scrubber = build_default_scrubber(extra_secrets=[self.api_key] if self.api_key else None)
            raise RefVisualError(
                "VLM_UNSAFE_ENDPOINT",
                f"Unsafe VLM base_url: {scrubber.scrub_text(str(exc))}",
            ) from exc

        self.base_url = raw_base
        self.pricing = pricing or ModelPricing(input_per_1m_usd=0.50, output_per_1m_usd=1.50)
        self.timeout_s = _require_finite_float("timeout_s", timeout_s, min_val=0.0, strict_min=True)
        self.max_retries = _require_bounded_int("max_retries", max_retries, min_val=0, max_val=5)
        self._transport = transport
        self._sleep = sleep_fn or time.sleep
        self._scrubber = build_default_scrubber(extra_secrets=[self.api_key] if self.api_key else None)

    def _default_transport(
        self, req: urllib.request.Request, timeout_s: float
    ) -> Tuple[int, Dict[str, str], bytes]:
        validate_asr_endpoint_url(
            req.full_url,
            allow_local_http=self.allow_local_http,
            resolve_dns=not self._is_loopback,
        )
        opener = urllib.request.build_opener(_VlmNoRedirectHandler())
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()} if resp.headers else {}
                raw = resp.read(MAX_VLM_RESPONSE_BYTES + 1)
                if len(raw) > MAX_VLM_RESPONSE_BYTES:
                    raise RefVisualError(
                        "VLM_RESPONSE_TOO_LARGE",
                        f"VLM HTTP response exceeded {MAX_VLM_RESPONSE_BYTES} bytes limit.",
                    )
                return int(getattr(resp, "status", 200)), hdrs, raw
        except urllib.error.HTTPError as exc:
            hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            err_body = exc.read(MAX_VLM_ERROR_BYTES)
            return int(exc.code), hdrs, err_body

    def _post_chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        max_tokens: int,
        operation: str,
        estimated_in_tokens: int,
        cost_guard: Optional[CostGuard] = None,
    ) -> Tuple[str, float, int, int]:
        if not self.api_key and not self._is_loopback:
            raise RefVisualError(
                "VLM_API_KEY_MISSING",
                "OpenAICompatVisionClient requires KNOWFLOW_VLM_API_KEY or OPENAI_API_KEY for non-local endpoints.",
            )
        est_usd = (
            max(1, estimated_in_tokens) * self.pricing.input_per_1m_usd
            + max(1, max_tokens) * self.pricing.output_per_1m_usd
        ) / 1_000_000.0
        if cost_guard is not None:
            cost_guard.check_pre_call(category="vlm", operation=operation, estimated_usd=est_usd)

        endpoint = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }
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
        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                raw_resp = transport_fn(req, self.timeout_s)
                if len(raw_resp) == 3:
                    status, resp_headers, raw_body = raw_resp
                else:
                    status, raw_body = raw_resp
                    resp_headers = {}
            except RefVisualError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                last_err = self._scrubber.scrub_text(f"Network error: {reason}")
                if attempt < self.max_retries:
                    self._sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise RefVisualError("VLM_REQUEST_FAILED", last_err) from None

            if status == 200:
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                    content = data["choices"][0]["message"]["content"]
                    if not isinstance(content, str):
                        raise ValueError(f"choice.message.content must be string, got {type(content).__name__}")
                    usage = data.get("usage") or {}
                    if not isinstance(usage, dict):
                        raise ValueError("usage must be an object")
                    raw_p = usage.get("prompt_tokens")
                    raw_c = usage.get("completion_tokens")
                    for tok_name, raw_tok in (("prompt_tokens", raw_p), ("completion_tokens", raw_c)):
                        if raw_tok is None:
                            continue
                        if isinstance(raw_tok, bool) or not isinstance(raw_tok, (int, float)):
                            raise ValueError(f"invalid {tok_name} type in usage")
                        ftok = float(raw_tok)
                        if not math.isfinite(ftok) or ftok < 0.0:
                            raise ValueError(f"invalid {tok_name} value in usage")
                    p_toks = int(raw_p) if raw_p is not None else 0
                    c_toks = int(raw_c) if raw_c is not None else 0
                except Exception as exc:
                    raise RefVisualError(
                        "VLM_RESPONSE_INVALID_JSON",
                        f"Malformed VLM response JSON: {self._scrubber.scrub_text(str(exc))}",
                    ) from None

                actual_usd = (
                    (p_toks * self.pricing.input_per_1m_usd + c_toks * self.pricing.output_per_1m_usd) / 1_000_000.0
                    if (p_toks > 0 or c_toks > 0)
                    else est_usd
                )
                if cost_guard is not None:
                    cost_guard.record_actual(
                        category="vlm",
                        operation=operation,
                        provider=self.provider_name,
                        model=self.model,
                        actual_usd=actual_usd,
                        estimated_usd=est_usd,
                        input_units=p_toks,
                        output_units=c_toks,
                        unit_type="tokens",
                    )
                return str(content), round(actual_usd, 6), p_toks, c_toks

            safe_body = self._scrubber.scrub_text(raw_body.decode("utf-8", errors="replace"))[:400]
            last_err = f"HTTP {status}: {safe_body}"
            if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                ra = parse_retry_after_seconds(resp_headers) if status in (429, 503) else None
                delay = ra if ra is not None else min(8.0, 0.5 * (2**attempt))
                self._sleep(delay)
                continue
            raise RefVisualError(f"VLM_HTTP_{status}", last_err)

        raise RefVisualError("VLM_REQUEST_FAILED", last_err)

    def probe_vision(
        self,
        *,
        cost_guard: Optional[CostGuard] = None,
    ) -> VisionProbeResult:
        """Probe whether the configured model/endpoint accepts `image_url` multimodal inputs."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Reply OK if you can see this 1x1 test image."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{_TINY_1X1_PNG_B64}",
                            "detail": "low",
                        },
                    },
                ],
            }
        ]
        try:
            _, cost_usd, _, _ = self._post_chat(
                messages,
                max_tokens=8,
                operation="ref_analyze_visual_probe",
                estimated_in_tokens=96,
                cost_guard=cost_guard,
            )
            return VisionProbeResult(
                supported=True,
                provider=self.provider_name,
                model=self.model,
                reason="Vision image_url probe succeeded.",
                cost_usd=cost_usd,
            )
        except RefVisualError as exc:
            low_msg = exc.message.lower()
            if exc.code in ("VLM_HTTP_400", "VLM_HTTP_404", "VLM_HTTP_422") and any(
                kw in low_msg
                for kw in ("image", "vision", "multimodal", "unsupported", "invalid_type", "content")
            ):
                return VisionProbeResult(
                    supported=False,
                    provider=self.provider_name,
                    model=self.model,
                    reason=exc.message,
                )
            raise

    def analyze_frames(
        self,
        frames: Sequence[SampledFrame],
        *,
        duration_s: float,
        scdet_events: Sequence[Tuple[float, float]],
        transcript_segments: Sequence[Dict[str, Any]],
        cost_guard: Optional[CostGuard] = None,
    ) -> VisualVlmOutput:
        if not frames:
            raise RefVisualError("REF_VISUAL_NO_FRAMES", "No frames provided for VLM analysis.")

        normalized_segs = _validate_transcript_segments(transcript_segments)
        seg_summary = [
            {
                "start_s": round(s["start_ms"] / 1000.0, 2),
                "end_s": round(s["end_ms"] / 1000.0, 2),
                "text": _sanitize_single_line(s["text"], max_len=80),
            }
            for s in normalized_segs[:25]
        ]
        scdet_summary = [round(t, 2) for t, _ in list(scdet_events)[:30]]
        frame_meta = [
            {"idx": f.index, "t_s": round(f.timestamp_s, 2), "src": f.source}
            for f in frames
        ]

        content_parts: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Analyze these sampled frames from a popular-science explainer video.\n"
                    f"Video duration_s={round(duration_s, 2)}, frame_count={len(frames)}.\n"
                    f"FFmpeg scdet timestamps_s={scdet_summary}.\n"
                    f"Frame timeline={json.dumps(frame_meta, ensure_ascii=False)}.\n"
                    f"Optional ASR segments={json.dumps(seg_summary, ensure_ascii=False)}.\n"
                    "Return STRICT JSON with keys:\n"
                    "- estimated_visual_change_s: positive number (average seconds between meaningful visual card/slide/scene changes)\n"
                    "- dominant_shot_types: list of up to 4 short tags (e.g. data_chart, editorial_card, timeline, talking_head, b_roll)\n"
                    "- camera_motion_style: short tag (e.g. mostly_static_slides, gentle_ken_burns, fast_cuts)\n"
                    "- color_palette_hint: short tag (e.g. dark_editorial, light_paper, high_contrast_accent)\n"
                    "- recommended_primitives: list of up to 4 KnowFlow primitives (data_chart, timeline_cycle, split_compare, evidence_doc, editorial_card, media_stage)\n"
                    "- pacing_notes: concise single-line summary (<= 140 chars)."
                ),
            }
        ]
        for f in frames:
            b64 = base64.b64encode(f.path.read_bytes()).decode("ascii")
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                        "detail": "low",
                    },
                }
            )

        messages = [
            {
                "role": "system",
                "content": "You are a visual pacing analyst for popular-science explainer videos. Output strictly valid JSON.",
            },
            {"role": "user", "content": content_parts},
        ]
        est_in_tokens = len(frames) * DEFAULT_TOKENS_PER_FRAME + 600
        raw_content, cost_usd, _, _ = self._post_chat(
            messages,
            max_tokens=512,
            operation="ref_analyze_visual",
            estimated_in_tokens=est_in_tokens,
            cost_guard=cost_guard,
        )
        obj = _parse_vlm_json_payload(raw_content)
        raw_est = obj.get("estimated_visual_change_s")
        est_s = _require_finite_float(
            "estimated_visual_change_s",
            raw_est,
            min_val=0.0,
            max_val=300.0,
            strict_min=True,
        )
        shot_types = [
            _sanitize_single_line(str(x), max_len=40)
            for x in (obj.get("dominant_shot_types") if isinstance(obj.get("dominant_shot_types"), list) else [])[:4]
            if isinstance(x, str) and x.strip()
        ]
        valid_primitives = {
            "data_chart",
            "timeline_cycle",
            "split_compare",
            "evidence_doc",
            "editorial_card",
            "media_stage",
        }
        rec_prims = [
            str(x).strip()
            for x in (
                obj.get("recommended_primitives") if isinstance(obj.get("recommended_primitives"), list) else []
            )[:4]
            if isinstance(x, str) and str(x).strip() in valid_primitives
        ]
        raw_cam = obj.get("camera_motion_style")
        raw_pal = obj.get("color_palette_hint")
        raw_notes = obj.get("pacing_notes")
        return VisualVlmOutput(
            estimated_visual_change_s=round(est_s, 2),
            dominant_shot_types=shot_types or ["editorial_card"],
            camera_motion_style=_sanitize_single_line(
                raw_cam if isinstance(raw_cam, str) and raw_cam.strip() else "mostly_static_slides",
                max_len=48,
            )
            or "mostly_static_slides",
            color_palette_hint=_sanitize_single_line(
                raw_pal if isinstance(raw_pal, str) and raw_pal.strip() else "neutral_editorial",
                max_len=48,
            )
            or "neutral_editorial",
            recommended_primitives=rec_prims or ["editorial_card", "data_chart"],
            pacing_notes=_sanitize_single_line(raw_notes if isinstance(raw_notes, str) else "", max_len=140),
            provider=self.provider_name,
            model=self.model,
            cost_usd=cost_usd,
        )


class DevStubVisionClient:
    """Deterministic offline VLM stub (for dev/smoke tests ONLY; strictly forbidden in `--prod`)."""

    provider_name = "dev_stub_vlm"
    model = "dev-stub-vlm-v1"
    dev_only = True

    def __init__(self, *, fixed_visual_change_s: Optional[float] = None, probe_supported: bool = True) -> None:
        if fixed_visual_change_s is not None:
            self._fixed_s: Optional[float] = _require_finite_float(
                "fixed_visual_change_s", fixed_visual_change_s, min_val=0.0, max_val=300.0, strict_min=True
            )
        else:
            self._fixed_s = None
        self._probe_supported = bool(probe_supported)

    def probe_vision(
        self,
        *,
        cost_guard: Optional[CostGuard] = None,
    ) -> VisionProbeResult:
        return VisionProbeResult(
            supported=self._probe_supported,
            provider=self.provider_name,
            model=self.model,
            reason="Offline dev stub vision probe." if self._probe_supported else "Simulated unsupported vision model.",
            cost_usd=0.0,
        )

    def analyze_frames(
        self,
        frames: Sequence[SampledFrame],
        *,
        duration_s: float,
        scdet_events: Sequence[Tuple[float, float]],
        transcript_segments: Sequence[Dict[str, Any]],
        cost_guard: Optional[CostGuard] = None,
    ) -> VisualVlmOutput:
        if self._fixed_s is not None:
            est_s = self._fixed_s
        elif len(scdet_events) >= 2:
            ts = sorted(t for t, _ in scdet_events)
            gaps = [ts[i] - ts[i - 1] for i in range(1, len(ts)) if ts[i] - ts[i - 1] > 0.2]
            est_s = sum(gaps) / len(gaps) if gaps else max(2.0, duration_s / max(1, len(scdet_events)))
        elif len(scdet_events) == 1 and duration_s > 0:
            est_s = max(2.0, duration_s / 2.0)
        elif transcript_segments and duration_s > 0:
            est_s = max(2.5, duration_s / max(1, len(transcript_segments)))
        else:
            est_s = 4.5

        est_s = round(max(0.5, min(60.0, est_s)), 2)
        return VisualVlmOutput(
            estimated_visual_change_s=est_s,
            dominant_shot_types=["editorial_card", "data_chart"],
            camera_motion_style="mostly_static_slides",
            color_palette_hint="neutral_editorial",
            recommended_primitives=["editorial_card", "data_chart"],
            pacing_notes=f"Deterministic offline estimate from {len(frames)} frames ({len(scdet_events)} scdet cuts).",
            provider=self.provider_name,
            model=self.model,
            cost_usd=0.0,
            warnings=["DEV_VLM_STUB_USED: offline deterministic visual rhythm estimate (not for --prod)."],
        )


def create_vlm_client(
    backend: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> VisualAnalysisClient:
    """Factory for M2-3 VLM backends (`openai_compat` default, or `dev_stub`)."""
    raw = (backend if backend is not None else (os.environ.get("KNOWFLOW_VLM_BACKEND") or "openai_compat")).strip()
    selected = raw.lower()
    if selected in ("openai_compat", "openai", "vlm"):
        return OpenAICompatVisionClient(api_key=api_key, base_url=base_url, model=model)
    if selected == "dev_stub":
        return DevStubVisionClient()
    safe_val = build_default_scrubber().scrub_text(raw)[:80]
    raise RefVisualError(
        "VLM_UNKNOWN_BACKEND",
        f"Unsupported vlm_backend {safe_val!r}; expected 'openai_compat' or 'dev_stub'.",
    )


def probe_video_duration_s(video_path: Path, *, timeout_s: int = 30) -> float:
    """Read video container duration in seconds via host `ffprobe`."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RefVisualError(
            "REF_FFPROBE_MISSING",
            "Host `ffprobe` not found in PATH; required to inspect video duration.",
        )
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path.resolve()),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RefVisualError("REF_VIDEO_PROBE_TIMEOUT", f"ffprobe timed out after {timeout_s}s.") from exc
    except OSError as exc:
        raise RefVisualError("REF_VIDEO_PROBE_FAILED", f"Failed to run ffprobe: {exc}") from exc

    if proc.returncode != 0:
        err = (proc.stderr or f"exit_code={proc.returncode}").strip()[:300]
        raise RefVisualError("REF_VIDEO_PROBE_FAILED", f"ffprobe failed for {video_path.name}: {err}")
    raw = (proc.stdout or "").strip()
    try:
        dur = float(raw)
    except ValueError as exc:
        raise RefVisualError("REF_VIDEO_PROBE_FAILED", f"ffprobe returned non-numeric duration {raw!r}.") from exc
    if not math.isfinite(dur) or dur <= 0.0:
        raise RefVisualError("REF_VIDEO_PROBE_FAILED", f"Video duration must be positive, got {dur!r}.")
    return dur


def detect_scdet_timestamps(
    video_path: Path,
    *,
    threshold: float = DEFAULT_SCDET_THRESHOLD,
    timeout_s: int = 120,
) -> Tuple[List[Tuple[float, float]], Optional[str]]:
    """Run FFmpeg `scdet` scene-change detector (zero OpenCV/PySceneDetect).

    Returns `(events, warning)` where `events` is a list of `(timestamp_s, score)` tuples.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RefVisualError(
            "REF_FFMPEG_MISSING",
            "Host `ffmpeg` not found in PATH; required for visual frame extraction.",
        )
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(video_path.resolve()),
        "-vf",
        f"scdet=threshold={threshold:.2f},metadata=mode=print",
        "-an",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return [], f"REF_VISUAL_SCDET_TIMEOUT: FFmpeg scdet timed out after {timeout_s}s; continuing with uniform frames."
    except OSError as exc:
        return [], f"REF_VISUAL_SCDET_FAILED: Failed to run FFmpeg scdet ({exc}); continuing with uniform frames."

    if proc.returncode != 0:
        snippet = (proc.stderr or "").strip()[:160]
        return [], f"REF_VISUAL_SCDET_FALLBACK: FFmpeg scdet exited {proc.returncode} ({snippet}); using uniform frames."

    stderr_text = proc.stderr or ""
    events: List[Tuple[float, float]] = []
    pending_score: Optional[float] = None
    for line in stderr_text.splitlines():
        m = _SCDET_LINE_RE.search(line)
        if m:
            score = float(m.group(1))
            ts = float(m.group(2))
            if math.isfinite(score) and math.isfinite(ts) and ts >= 0.0 and score >= threshold:
                events.append((ts, score))
            pending_score = None
            continue
        ms = _SCDET_SCORE_ONLY_RE.search(line)
        if ms:
            val = float(ms.group(1))
            pending_score = val if math.isfinite(val) else None
            continue
        mt = _SCDET_TIME_ONLY_RE.search(line)
        if mt and pending_score is not None and pending_score >= threshold:
            ts = float(mt.group(1))
            if math.isfinite(ts) and ts >= 0.0:
                events.append((ts, pending_score))
            pending_score = None

    # Deduplicate near-identical timestamps (< 0.25s apart), keeping highest score
    events.sort(key=lambda pair: pair[0])
    deduped: List[Tuple[float, float]] = []
    for ts, sc in events:
        if deduped and abs(ts - deduped[-1][0]) < 0.25:
            if sc > deduped[-1][1]:
                deduped[-1] = (ts, sc)
        else:
            deduped.append((ts, sc))
    return deduped, None


def plan_sample_timestamps(
    duration_s: float,
    *,
    interval_s: float = DEFAULT_SAMPLE_INTERVAL_S,
    max_frames: int = DEFAULT_MAX_FRAMES,
    scdet_events: Sequence[Tuple[float, float]] = (),
    scdet_min_gap_s: float = DEFAULT_SCDET_MIN_GAP_S,
) -> List[Tuple[float, str, Optional[float]]]:
    """Plan uniform primary timestamps + `scdet` auxiliary timestamps within `max_frames` cap.

    Returns chronologically sorted list of `(timestamp_s, source, scdet_score)`.
    """
    dur = _require_finite_float("duration_s", duration_s, min_val=0.0, strict_min=True)
    step = _require_finite_float("interval_s", interval_s, min_val=0.5, max_val=30.0)
    cap = _require_bounded_int("max_frames", max_frames, min_val=1, max_val=HARD_MAX_FRAMES)
    min_gap = _require_finite_float("scdet_min_gap_s", scdet_min_gap_s, min_val=0.0, max_val=10.0)

    # Reserve up to 20% of frame budget (capped at 12) for scdet auxiliary frames when scdet has hits
    max_end = max(0.0, dur - 0.05)
    raw_uniform_count = max(1, int(math.floor(max_end / step)) + 1)

    aux_budget = 0
    if scdet_events and cap >= 5:
        aux_budget = min(12, max(1, cap // 5), len(scdet_events))

    uniform_budget = max(1, cap - aux_budget) if raw_uniform_count > (cap - aux_budget) else min(cap, raw_uniform_count)
    eff_step = max(step, max_end / max(1, uniform_budget - 1)) if uniform_budget > 1 else step

    planned: List[Tuple[float, str, Optional[float]]] = []
    if uniform_budget == 1:
        planned.append((round(min(max_end, dur * 0.5), 3), "uniform", None))
    else:
        for i in range(uniform_budget):
            t = min(max_end, i * eff_step)
            planned.append((round(t, 3), "uniform", None))

    # Add highest-score scdet auxiliary frames that are sufficiently separated from existing timestamps
    remaining_slots = cap - len(planned)
    if remaining_slots > 0 and scdet_events:
        ranked_scdet = sorted(
            ((min(max_end, max(0.0, float(t))), float(sc)) for t, sc in scdet_events if math.isfinite(t) and math.isfinite(sc)),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for ts, sc in ranked_scdet:
            if remaining_slots <= 0:
                break
            if all(abs(ts - existing[0]) >= min_gap for existing in planned):
                planned.append((round(ts, 3), "scdet", round(sc, 2)))
                remaining_slots -= 1

    planned.sort(key=lambda item: (item[0], 0 if item[1] == "uniform" else 1))
    return planned[:cap]


def extract_sampled_frames(
    video_path: Path,
    dest_dir: Path,
    plan: Sequence[Tuple[float, str, Optional[float]]],
    *,
    max_long_edge: int = DEFAULT_MAX_LONG_EDGE,
    timeout_s: int = 30,
) -> List[SampledFrame]:
    """Extract planned frames via host FFmpeg scaled to `long_edge <= max_long_edge`."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RefVisualError(
            "REF_FFMPEG_MISSING",
            "Host `ffmpeg` not found in PATH; required to extract video frames.",
        )
    edge = _require_bounded_int("max_long_edge", max_long_edge, min_val=128, max_val=HARD_MAX_LONG_EDGE)
    scale_filter = f"scale=w='if(gte(iw,ih),min(iw,{edge}),-2)':h='if(gte(iw,ih),-2,min(ih,{edge}))'"
    resolved_video = str(video_path.resolve())

    frames: List[SampledFrame] = []
    for idx, (ts, src_kind, sc_score) in enumerate(plan, start=1):
        out_jpg = dest_dir / f"frame_{idx:03d}_{src_kind}_{int(round(ts * 1000))}ms.jpg"
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            resolved_video,
            "-frames:v",
            "1",
            "-vf",
            scale_filter,
            "-q:v",
            "4",
            str(out_jpg),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            raise RefVisualError(
                "REF_FRAME_EXTRACT_TIMEOUT",
                f"FFmpeg frame extraction timed out at t={ts:.2f}s for {video_path.name}.",
            ) from exc
        except OSError as exc:
            raise RefVisualError("REF_FRAME_EXTRACT_FAILED", f"Failed to run FFmpeg: {exc}") from exc

        if proc.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0:
            frames.append(
                SampledFrame(
                    index=len(frames) + 1,
                    timestamp_s=ts,
                    source=src_kind,
                    path=out_jpg,
                    scdet_score=sc_score,
                )
            )
    if not frames:
        raise RefVisualError(
            "REF_FRAME_EXTRACT_FAILED",
            f"FFmpeg extracted 0 valid frames from {video_path.name}.",
        )
    return frames


def _validate_transcript_segments(
    raw_segs: Sequence[Any],
    *,
    source_label: str = "transcript_segments",
) -> List[Dict[str, Any]]:
    validated: List[Dict[str, Any]] = []
    for idx, seg in enumerate(raw_segs):
        if not isinstance(seg, dict):
            raise RefVisualError(
                "REF_TRANSCRIPT_INVALID",
                f"Transcript segment[{idx}] in {source_label} must be an object.",
            )
        raw_start = seg.get("start_ms", 0)
        if isinstance(raw_start, bool) or not isinstance(raw_start, (int, float)) or not math.isfinite(float(raw_start)) or float(raw_start) < 0:
            raise RefVisualError(
                "REF_TRANSCRIPT_INVALID",
                f"Transcript segment[{idx}].start_ms in {source_label} must be a non-negative finite number.",
            )
        raw_end = seg.get("end_ms", raw_start)
        if isinstance(raw_end, bool) or not isinstance(raw_end, (int, float)) or not math.isfinite(float(raw_end)) or float(raw_end) < 0:
            raise RefVisualError(
                "REF_TRANSCRIPT_INVALID",
                f"Transcript segment[{idx}].end_ms in {source_label} must be a non-negative finite number.",
            )
        if float(raw_end) < float(raw_start):
            raise RefVisualError(
                "REF_TRANSCRIPT_INVALID",
                f"Transcript segment[{idx}].end_ms ({raw_end}) cannot be less than start_ms ({raw_start}) in {source_label}.",
            )
        raw_text = seg.get("text", "")
        if raw_text is None:
            raw_text = ""
        if not isinstance(raw_text, str):
            raise RefVisualError(
                "REF_TRANSCRIPT_INVALID",
                f"Transcript segment[{idx}].text in {source_label} must be a string.",
            )
        validated.append(
            {
                "start_ms": float(raw_start),
                "end_ms": float(raw_end),
                "text": raw_text,
            }
        )
    return validated


def _load_optional_transcript_segments(transcript_path: Optional[Path | str]) -> List[Dict[str, Any]]:
    if transcript_path is None:
        return []
    tp = Path(transcript_path)
    try:
        _check_path_and_ancestors_not_symlink(tp, label="transcript_path")
        if not tp.is_file():
            raise RefVisualError("REF_TRANSCRIPT_NOT_FOUND", f"Transcript JSON not found: {tp}")
        if tp.stat().st_size > MAX_TRANSCRIPT_JSON_BYTES:
            raise RefVisualError(
                "REF_TRANSCRIPT_TOO_LARGE",
                f"Transcript JSON exceeds {MAX_TRANSCRIPT_JSON_BYTES} bytes limit: {tp.name}",
            )
    except RefManifestError as exc:
        raise RefVisualError(exc.code, exc.message) from exc
    except OSError as exc:
        raise RefVisualError("REF_INPUT_IO_ERROR", f"Cannot access transcript_path {tp}: {exc}") from exc
    try:
        data = json.loads(tp.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RefVisualError("REF_TRANSCRIPT_INVALID", f"Failed to parse transcript JSON {tp.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise RefVisualError("REF_TRANSCRIPT_INVALID", f"Transcript JSON root must be object: {tp.name}")
    raw_segs = data.get("segments", [])
    if not isinstance(raw_segs, list):
        raise RefVisualError("REF_TRANSCRIPT_INVALID", f"Transcript JSON `segments` must be list: {tp.name}")
    return _validate_transcript_segments(raw_segs, source_label=tp.name)


@dataclass(frozen=True)
class VisualAnalysisResult:
    """Structured return object for `analyze_visual_video`."""

    source_path: Path
    output_dir: Path
    visual_rhythm_path: Path
    visual_analysis_path: Path
    duration_s: float
    frame_count: int
    uniform_frame_count: int
    scdet_frame_count: int
    estimated_visual_change_s: float
    clamped_visual_change_s: float
    rhythm_clamped_to_floor: bool
    vlm_provider: str
    vlm_model: str
    cost_usd: float
    visual_rhythm: Dict[str, Any]
    visual_analysis: Dict[str, Any]
    kept_frames_dir: Optional[Path] = None
    manifest_updated: bool = False
    warnings: List[str] = field(default_factory=list)


def analyze_visual_video(
    video_path: Path | str,
    *,
    output_dir: Optional[Path | str] = None,
    output_path: Optional[Path | str] = None,
    transcript_path: Optional[Path | str] = None,
    profile_name: Optional[str] = None,
    vlm_backend: Optional[str] = None,
    vlm_client: Optional[VisualAnalysisClient] = None,
    prod: bool = False,
    max_cost_usd: Optional[float] = None,
    cost_guard: Optional[CostGuard] = None,
    telemetry: Optional[TelemetryRecorder] = None,
    interval_s: float = DEFAULT_SAMPLE_INTERVAL_S,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_long_edge: int = DEFAULT_MAX_LONG_EDGE,
    scdet_threshold: float = DEFAULT_SCDET_THRESHOLD,
    scdet_min_gap_s: float = DEFAULT_SCDET_MIN_GAP_S,
    keep_frames: bool = False,
    manifest_path: Optional[Path | str] = None,
    item_id: Optional[str] = None,
    lock_timeout: float = 10.0,
) -> VisualAnalysisResult:
    """Extract uniform + `scdet` frames, probe Vision, run VLM, and emit `visual_rhythm.yaml`."""
    if output_dir is not None and output_path is not None:
        raise RefVisualError(
            "REF_INVALID_ARGUMENT",
            "Specify at most one of output_dir or output_path (mutually exclusive).",
        )

    # 1. Fail-fast parameter & input validation (ZERO FFmpeg / ZERO paid VLM calls)
    step_s = _require_finite_float("interval_s", interval_s, min_val=0.5, max_val=30.0)
    frame_cap = _require_bounded_int("max_frames", max_frames, min_val=1, max_val=HARD_MAX_FRAMES)
    edge_px = _require_bounded_int("max_long_edge", max_long_edge, min_val=128, max_val=HARD_MAX_LONG_EDGE)
    sc_thresh = _require_finite_float("scdet_threshold", scdet_threshold, min_val=0.0, max_val=100.0, strict_min=True)
    sc_gap = _require_finite_float("scdet_min_gap_s", scdet_min_gap_s, min_val=0.0, max_val=10.0)
    lock_to = _require_finite_float("lock_timeout", lock_timeout, min_val=0.0, max_val=600.0, strict_min=True)

    src = Path(video_path)
    try:
        _check_path_and_ancestors_not_symlink(src, label="video_path")
        if not src.is_file():
            raise RefVisualError("REF_VIDEO_NOT_FOUND", f"Video file not found: {src}")
        if src.stat().st_size <= 0:
            raise RefVisualError("REF_VIDEO_EMPTY", f"Video file is empty: {src.name}")
    except RefManifestError as exc:
        raise RefVisualError(exc.code, exc.message) from exc
    except OSError as exc:
        raise RefVisualError("REF_INPUT_IO_ERROR", f"Cannot access video_path {src}: {exc}") from exc
    if classify_media_kind(src) != "video":
        raise RefVisualError(
            "REF_UNSUPPORTED_MEDIA",
            f"Expected a video file for analyze-visual, got {src.name!r}.",
        )

    transcript_segs = _load_optional_transcript_segments(transcript_path)

    if output_path is not None:
        rhythm_path = Path(output_path)
        out_root = rhythm_path.parent
    elif output_dir is not None:
        out_root = Path(output_dir)
        rhythm_path = out_root / "visual_rhythm.yaml"
    else:
        out_root = src.parent / f"{src.stem}_visual"
        rhythm_path = out_root / "visual_rhythm.yaml"
    analysis_path = out_root / "visual_analysis.json"
    lock_path = out_root / ".knowflow_ref.lock"
    frames_dest = out_root / "frames"

    try:
        _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
        if out_root.exists() and not out_root.is_dir():
            raise RefVisualError("REF_INVALID_OUTPUT_PATH", f"output_dir is not a directory: {out_root}")
        for out_p in (rhythm_path, analysis_path, lock_path):
            _check_path_and_ancestors_not_symlink(out_p, label=out_p.name)
            if out_p.exists() and out_p.is_dir():
                raise RefVisualError(
                    "REF_INVALID_OUTPUT_PATH",
                    f"Cannot overwrite existing directory as output file: {out_p}",
                )
        resolved_rhythm = rhythm_path.resolve()
        if resolved_rhythm == analysis_path.resolve():
            raise RefVisualError(
                "REF_INVALID_OUTPUT_PATH",
                f"output_path cannot collide with visual_analysis.json: {rhythm_path}",
            )
        if resolved_rhythm == lock_path.resolve():
            raise RefVisualError(
                "REF_INVALID_OUTPUT_PATH",
                f"output_path cannot collide with .knowflow_ref.lock: {rhythm_path}",
            )
        if keep_frames:
            if resolved_rhythm == frames_dest.resolve():
                raise RefVisualError(
                    "REF_INVALID_OUTPUT_PATH",
                    f"output_path cannot collide with frames directory when keep_frames=True: {rhythm_path}",
                )
            _check_path_and_ancestors_not_symlink(frames_dest, label="frames")
            if frames_dest.exists() and not frames_dest.is_dir():
                raise RefVisualError(
                    "REF_INVALID_OUTPUT_PATH",
                    f"Cannot create frames directory over existing file: {frames_dest}",
                )
            if frames_dest.exists() and frames_dest.is_dir():
                for entry in frames_dest.iterdir():
                    if entry.is_symlink():
                        raise RefVisualError(
                            "REF_SYMLINK_FORBIDDEN",
                            f"Symlink entry forbidden inside frames directory: {entry}",
                        )
                    if entry.is_dir() and entry.name.startswith("frame_") and entry.name.endswith(".jpg"):
                        raise RefVisualError(
                            "REF_INVALID_OUTPUT_PATH",
                            f"Cannot overwrite existing directory as frame file: {entry}",
                        )
    except RefManifestError as exc:
        raise RefVisualError(exc.code, exc.message) from exc
    except OSError as exc:
        raise RefVisualError("REF_OUTPUT_IO_ERROR", f"Failed checking output paths: {exc}") from exc

    # Fail-fast manifest & explicit item_id validation BEFORE any FFmpeg or VLM calls
    if manifest_path is not None:
        mp_pre = Path(manifest_path)
        pre_manifest = load_import_manifest(mp_pre)
        if item_id is not None and not any(it.item_id == item_id for it in pre_manifest.items):
            raise RefManifestError(
                "REF_ITEM_NOT_FOUND",
                f"Item ID {item_id!r} not found in manifest {mp_pre}",
            )

    guard = cost_guard
    if guard is None and max_cost_usd is not None:
        guard = CostGuard(max_cost_usd=max_cost_usd)

    client = vlm_client or create_vlm_client(vlm_backend)
    if prod and getattr(client, "dev_only", False):
        raise RefVisualError(
            "DEV_VLM_FORBIDDEN_IN_PROD",
            "DevStubVisionClient is strictly forbidden when --prod is enabled. "
            "Configure --vlm-backend openai_compat with a Vision-capable model.",
        )
    if isinstance(client, OpenAICompatVisionClient) and not client.api_key and not client._is_loopback:
        raise RefVisualError(
            "VLM_API_KEY_MISSING",
            "OpenAICompatVisionClient requires KNOWFLOW_VLM_API_KEY or OPENAI_API_KEY for non-local endpoints.",
        )

    # 2. Zero-cost local ffmpeg presence check + ffprobe duration validation BEFORE any paid VLM probe
    if not shutil.which("ffmpeg"):
        raise RefVisualError(
            "REF_FFMPEG_MISSING",
            "Host `ffmpeg` not found in PATH; required for visual frame extraction.",
        )
    duration_s = probe_video_duration_s(src)

    # 3. Vision capability probe BEFORE heavy FFmpeg scdet & frame extraction
    probe = client.probe_vision(cost_guard=guard)
    if not probe.supported:
        raise RefVisualError(
            "REF_VISION_UNSUPPORTED",
            f"Configured VLM ({probe.provider}/{probe.model}) does not support Vision inputs: {probe.reason}",
        )

    # 4. FFmpeg scdet + uniform/scdet frame extraction in TemporaryDirectory
    warnings: List[str] = []
    scdet_events, scdet_warn = detect_scdet_timestamps(src, threshold=sc_thresh)
    if scdet_warn:
        warnings.append(scdet_warn)

    plan = plan_sample_timestamps(
        duration_s,
        interval_s=step_s,
        max_frames=frame_cap,
        scdet_events=scdet_events,
        scdet_min_gap_s=sc_gap,
    )

    kept_frames_dir: Optional[Path] = None
    with tempfile.TemporaryDirectory(prefix="knowflow_ref_visual_") as tmpdir:
        frames = extract_sampled_frames(src, Path(tmpdir), plan, max_long_edge=edge_px)
        uniform_count = sum(1 for f in frames if f.source == "uniform")
        scdet_count = sum(1 for f in frames if f.source == "scdet")

        # 4. Run VLM analysis on sampled frames + optional ASR semantic segments
        vlm_out = client.analyze_frames(
            frames,
            duration_s=duration_s,
            scdet_events=scdet_events,
            transcript_segments=transcript_segs,
            cost_guard=guard,
        )
        warnings.extend(vlm_out.warnings)

        raw_est_s = _require_finite_float(
            "estimated_visual_change_s",
            vlm_out.estimated_visual_change_s,
            min_val=0.0,
            max_val=300.0,
            strict_min=True,
        )
        raw_est_s = round(raw_est_s, 2)
        if raw_est_s < MIN_VISUAL_CHANGE_S:
            clamped_s = MIN_VISUAL_CHANGE_S
            clamped_flag = True
            warnings.append(
                f"RHYTHM_CLAMPED_TO_FLOOR: estimated_visual_change_s={raw_est_s}s clamped to {MIN_VISUAL_CHANGE_S}s"
            )
        else:
            clamped_s = raw_est_s
            clamped_flag = False

        total_cost_usd = round(
            _require_finite_float("probe.cost_usd", probe.cost_usd, min_val=0.0)
            + _require_finite_float("vlm_out.cost_usd", vlm_out.cost_usd, min_val=0.0),
            6,
        )

        raw_prof = (profile_name or src.stem or "visual_style").strip()
        safe_prof = _SAFE_PROFILE_NAME_RE.sub("_", raw_prof).strip("._-")[:64].strip("._-") or "visual_style"

        # Stage-2 compatible visual_rhythm.yaml:
        # Preserves raw `estimated_visual_change_s` + `clamped_visual_change_s` + `rhythm_clamped_to_floor`,
        # and intentionally omits derived `effective_visual_change_s` so Stage 2 emits ZERO DERIVED_FIELD_IGNORED warnings.
        visual_rhythm: Dict[str, Any] = {
            "schema_version": "1.0",
            "profile_name": safe_prof,
            "estimated_visual_change_s": raw_est_s,
            "clamped_visual_change_s": clamped_s,
            "floor_min_visual_change_s": MIN_VISUAL_CHANGE_S,
            "rhythm_clamped_to_floor": clamped_flag,
            "camera_motion_style": vlm_out.camera_motion_style,
            "color_palette_hint": vlm_out.color_palette_hint,
            "dominant_shot_types": list(vlm_out.dominant_shot_types),
            "recommended_primitives": list(vlm_out.recommended_primitives),
            "pacing_notes": vlm_out.pacing_notes,
            "source_video": src.name,
            "generated_at": _utc_now_iso(),
        }

        visual_analysis: Dict[str, Any] = {
            "schema_version": "1.0",
            "generated_at": _utc_now_iso(),
            "source_video": src.name,
            "duration_s": round(duration_s, 3),
            "sampling": {
                "interval_s": step_s,
                "max_frames": frame_cap,
                "max_long_edge": edge_px,
                "scdet_threshold": sc_thresh,
                "frame_count": len(frames),
                "uniform_frame_count": uniform_count,
                "scdet_frame_count": scdet_count,
                "scdet_detected_count": len(scdet_events),
                "frames": [
                    {
                        "index": f.index,
                        "timestamp_s": f.timestamp_s,
                        "source": f.source,
                        "scdet_score": f.scdet_score,
                    }
                    for f in frames
                ],
            },
            "vlm": {
                "provider": vlm_out.provider,
                "model": vlm_out.model,
                "probe_supported": probe.supported,
                "cost_usd": total_cost_usd,
            },
            "rhythm": {
                "estimated_visual_change_s": raw_est_s,
                "clamped_visual_change_s": clamped_s,
                "floor_min_visual_change_s": MIN_VISUAL_CHANGE_S,
                "rhythm_clamped_to_floor": clamped_flag,
                "dominant_shot_types": list(vlm_out.dominant_shot_types),
                "camera_motion_style": vlm_out.camera_motion_style,
                "color_palette_hint": vlm_out.color_palette_hint,
                "recommended_primitives": list(vlm_out.recommended_primitives),
                "pacing_notes": vlm_out.pacing_notes,
            },
            "transcript_segments_used": len(transcript_segs),
            "warnings": list(warnings),
        }

        yaml_text = _dump_writing_style_yaml(visual_rhythm)
        # Validate JSON serializability BEFORE acquiring lock or touching disk
        json.dumps(visual_analysis, ensure_ascii=False, allow_nan=False)

        # 5. Create output_dir & write all artifacts atomically under unified JobLock
        try:
            _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
            out_root.mkdir(parents=True, exist_ok=True)
            _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
            _check_path_and_ancestors_not_symlink(lock_path, label=".knowflow_ref.lock")
        except RefManifestError as exc:
            raise RefVisualError(exc.code, exc.message) from exc
        except OSError as exc:
            raise RefVisualError("REF_OUTPUT_IO_ERROR", f"Cannot prepare output_dir {out_root}: {exc}") from exc

        lock = JobLock(lock_path, timeout=lock_to)
        try:
            with lock:
                for out_p in (rhythm_path, analysis_path):
                    _check_path_and_ancestors_not_symlink(out_p, label=out_p.name)
                    if out_p.exists() and out_p.is_dir():
                        raise RefVisualError(
                            "REF_INVALID_OUTPUT_PATH",
                            f"Cannot overwrite existing directory as output file: {out_p}",
                        )
                if keep_frames:
                    _check_path_and_ancestors_not_symlink(frames_dest, label="frames")
                    if frames_dest.exists() and not frames_dest.is_dir():
                        raise RefVisualError(
                            "REF_INVALID_OUTPUT_PATH",
                            f"Cannot create frames directory over existing file: {frames_dest}",
                        )
                    if frames_dest.exists():
                        for f in frames:
                            dest_jpg = frames_dest / f.path.name
                            _check_path_and_ancestors_not_symlink(dest_jpg, label=dest_jpg.name)
                            if dest_jpg.exists() and dest_jpg.is_dir():
                                raise RefVisualError(
                                    "REF_INVALID_OUTPUT_PATH",
                                    f"Cannot overwrite existing directory as frame file: {dest_jpg}",
                                )

                atomic_write_text(rhythm_path, yaml_text)
                atomic_write_json(analysis_path, visual_analysis)

                if keep_frames:
                    frames_dest.mkdir(parents=True, exist_ok=True)
                    _check_path_and_ancestors_not_symlink(frames_dest, label="frames")
                    for f in frames:
                        dest_jpg = frames_dest / f.path.name
                        _check_path_and_ancestors_not_symlink(dest_jpg, label=dest_jpg.name)
                        if dest_jpg.exists() and dest_jpg.is_dir():
                            raise RefVisualError(
                                "REF_INVALID_OUTPUT_PATH",
                                f"Cannot overwrite existing directory as frame file: {dest_jpg}",
                            )
                        tmp_copy: Optional[Path] = None
                        try:
                            with tempfile.NamedTemporaryFile(
                                dir=str(frames_dest),
                                prefix=f".{dest_jpg.name}.",
                                suffix=".tmp",
                                delete=False,
                            ) as tf:
                                tmp_copy = Path(tf.name)
                                with f.path.open("rb") as src_f:
                                    shutil.copyfileobj(src_f, tf)
                                tf.flush()
                                os.fsync(tf.fileno())
                            tmp_copy.replace(dest_jpg)
                            tmp_copy = None
                        finally:
                            if tmp_copy is not None:
                                try:
                                    tmp_copy.unlink(missing_ok=True)
                                except OSError:
                                    pass
                    written_names = {f.path.name for f in frames}
                    for existing in frames_dest.iterdir():
                        if (
                            existing.name not in written_names
                            and existing.name.startswith("frame_")
                            and existing.name.endswith(".jpg")
                            and not existing.is_symlink()
                            and existing.is_file()
                        ):
                            existing.unlink(missing_ok=True)
                    kept_frames_dir = frames_dest
        except RefManifestError as exc:
            raise RefVisualError(exc.code, exc.message) from exc
        except JobLockTimeoutError as exc:
            raise RefVisualError("REF_LOCK_TIMEOUT", str(exc)) from exc
        except OSError as exc:
            raise RefVisualError("REF_OUTPUT_IO_ERROR", f"Failed writing visual analysis outputs: {exc}") from exc

    # 6. Optional import_manifest.json checkpoint update
    manifest_updated = False
    if manifest_path is not None:
        mp = Path(manifest_path)
        manifest = load_import_manifest(mp)
        target_id = item_id
        if target_id is None:
            rel_src = _try_rel_posix(src, mp.parent)
            if rel_src is not None:
                for it in manifest.items:
                    if it.rel_path == rel_src:
                        target_id = it.item_id
                        break
        if target_id is not None:
            rel_a = _try_rel_posix(analysis_path, mp.parent)
            if rel_a is None:
                warnings.append(
                    f"REF_MANIFEST_ARTIFACT_OUTSIDE_ROOT: output_dir ({out_root.name}) is outside "
                    f"manifest root ({mp.parent.name}); analysis_path was not stored in manifest."
                )
            mark_item_status(
                mp,
                target_id,
                status="analyzed",
                analysis_path=rel_a if rel_a is not None else _UNSET,
                duration_ms=int(round(duration_s * 1000)),
                lock_timeout=lock_to,
            )
            manifest_updated = True
        else:
            warnings.append(
                f"REF_MANIFEST_ITEM_UNMATCHED: could not match {src.name} in {mp.name}; pass --item-id explicitly."
            )

    if telemetry is not None:
        telemetry.record_event(
            "ref_analyze_visual",
            {
                "source_video": src.name,
                "duration_s": round(duration_s, 3),
                "frame_count": len(frames),
                "uniform_frame_count": uniform_count,
                "scdet_frame_count": scdet_count,
                "estimated_visual_change_s": raw_est_s,
                "clamped_visual_change_s": clamped_s,
                "rhythm_clamped_to_floor": clamped_flag,
                "cost_usd": total_cost_usd,
            },
        )

    return VisualAnalysisResult(
        source_path=src,
        output_dir=out_root,
        visual_rhythm_path=rhythm_path,
        visual_analysis_path=analysis_path,
        duration_s=round(duration_s, 3),
        frame_count=len(frames),
        uniform_frame_count=uniform_count,
        scdet_frame_count=scdet_count,
        estimated_visual_change_s=raw_est_s,
        clamped_visual_change_s=clamped_s,
        rhythm_clamped_to_floor=clamped_flag,
        vlm_provider=vlm_out.provider,
        vlm_model=vlm_out.model,
        cost_usd=total_cost_usd,
        visual_rhythm=visual_rhythm,
        visual_analysis=visual_analysis,
        kept_frames_dir=kept_frames_dir,
        manifest_updated=manifest_updated,
        warnings=warnings,
    )
