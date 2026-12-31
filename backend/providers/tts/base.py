"""Provider-agnostic TTS contracts, strict spoken-text builder, and SSRF endpoint guard."""

from __future__ import annotations

import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional, Tuple

from backend.schemas.script import CompiledChapterScriptSchema, TextSpanSchema

PronStrategy = Literal["phoneme", "homophone", "none"]

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class TtsError(RuntimeError):
    """Structured TTS synthesis or validation error."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class TtsRequest:
    """Normalized chapter-level TTS synthesis request (spoken text ONLY, never display)."""

    chapter_id: str
    spoken_text: str
    voice_id: str
    pron_strategy: PronStrategy = "phoneme"
    prod: bool = False
    ref_audio_path: Optional[Path] = None
    ref_text: Optional[str] = None
    audio_format: Literal["wav", "mp3"] = "wav"
    sample_rate: int = 44100
    speed: float = 1.0


@dataclass(frozen=True)
class TtsResult:
    """Result returned by a TTS provider for a single chapter."""

    provider: str
    model: str
    voice_id: str
    audio_bytes: bytes
    audio_format: Literal["wav", "mp3"]
    synthesized_text: str
    pron_strategy_used: PronStrategy
    cost_usd: float = 0.0
    sample_rate: Optional[int] = None
    warnings: List[str] = field(default_factory=list)


def chapter_has_pron_overrides(chapter: CompiledChapterScriptSchema) -> bool:
    """Return True if any Beat or Span in the chapter carries a pronunciation override."""
    for beat in chapter.beats:
        if beat.pron_overrides:
            return True
        for span in beat.spans:
            if span.pron_override is not None:
                return True
    return False


def _render_span_spoken(
    span: TextSpanSchema,
    *,
    pron_strategy: PronStrategy,
    warnings: List[str],
) -> str:
    """Render a single TextSpan using ONLY `span.spoken_text` and `span.pron_override`."""
    base_spoken = span.spoken_text
    ov = span.pron_override
    if ov is None or pron_strategy == "none":
        return base_spoken

    if pron_strategy == "phoneme":
        phoneme_markup = "".join(
            f"<|phoneme_start|>{syl}<|phoneme_end|>" for syl in ov.syllables
        )
        if base_spoken == ov.target:
            return phoneme_markup
        if ov.target and ov.target in base_spoken:
            return base_spoken.replace(ov.target, phoneme_markup, 1)
        warnings.append(
            f"PRON_TARGET_NOT_IN_SPOKEN: beat={span.beat_id} span={span.span_id} target={ov.target!r}"
        )
        return base_spoken

    if pron_strategy == "homophone":
        if ov.homophone_fallback:
            if base_spoken == ov.target:
                return ov.homophone_fallback
            if ov.target and ov.target in base_spoken:
                return base_spoken.replace(ov.target, ov.homophone_fallback, 1)
            warnings.append(
                f"PRON_TARGET_NOT_IN_SPOKEN: beat={span.beat_id} span={span.span_id} target={ov.target!r}"
            )
            return base_spoken
        warnings.append(
            f"PRON_HOMOPHONE_FALLBACK_MISSING: beat={span.beat_id} span={span.span_id} target={ov.target!r}"
        )
        return base_spoken

    raise TtsError("TTS_INVALID_PRON_STRATEGY", f"Unsupported pron_strategy: {pron_strategy!r}")


def build_chapter_tts_text(
    chapter: CompiledChapterScriptSchema,
    *,
    pron_strategy: PronStrategy = "phoneme",
) -> Tuple[str, List[str]]:
    """Build chapter-level TTS input strictly from `spans[].spoken_text` (NEVER `display`).

    Returns `(synthesized_text, warnings)`.
    """
    if pron_strategy not in ("phoneme", "homophone", "none"):
        raise TtsError(
            "TTS_INVALID_PRON_STRATEGY",
            f"Unsupported pron_strategy: {pron_strategy!r}",
        )

    warnings: List[str] = []
    beat_lines: List[str] = []

    for beat in chapter.beats:
        parts = [
            _render_span_spoken(span, pron_strategy=pron_strategy, warnings=warnings)
            for span in beat.spans
        ]
        line = "".join(parts).strip()
        if line:
            beat_lines.append(line)

    if pron_strategy == "none" and chapter_has_pron_overrides(chapter):
        warnings.append(
            f"DEV_POLYPHONE_BYPASSED: chapter={chapter.chapter_id} pron_overrides ignored under pron_strategy='none'"
        )

    text = "\n".join(beat_lines).strip()
    if not text:
        raise TtsError(
            "TTS_EMPTY_TEXT",
            f"Chapter {chapter.chapter_id} produced empty spoken text for TTS.",
        )
    return text, warnings


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if IP is non-global (private, loopback, link-local, multicast, reserved, etc.)."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        if _is_forbidden_ip(ip.ipv4_mapped):
            return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def _is_loopback_host(host: str) -> bool:
    low = host.lower().rstrip(".")
    if low == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(low)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return ip.ipv4_mapped.is_loopback
        return ip.is_loopback
    except ValueError:
        return False


def validate_tts_endpoint_url(
    url: str,
    *,
    allow_local_http: bool = False,
    resolve_dns: bool = False,
) -> str:
    """Validate TTS endpoint URL against SSRF, plaintext HTTP, and userinfo smuggling.

    - Requires `https://` by default.
    - When `allow_local_http=True`, allows `http://` ONLY for explicit loopback hosts
      (`localhost`, `127.0.0.1`, `::1`).
    - Blocks private/loopback/link-local/metadata/non-global IP literals (including IPv4-mapped IPv6
      and numeric/octal/hex IPv4 encodings via `socket.inet_aton`).
    """
    if not isinstance(url, str) or not url.strip():
        raise TtsError("SSRF_INVALID_URL", "TTS endpoint URL must be a non-empty string.")
    if _CONTROL_CHAR_RE.search(url):
        raise TtsError("SSRF_INVALID_URL", "TTS endpoint URL must not contain control characters.")

    raw = url.strip()
    parsed = urllib.parse.urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise TtsError("SSRF_BLOCKED", f"Unsupported URL scheme {scheme!r}; expected https.")

    if parsed.username is not None or parsed.password is not None:
        raise TtsError("SSRF_BLOCKED", "URL userinfo (user:pass@host) is forbidden.")

    host = parsed.hostname
    if not host:
        raise TtsError("SSRF_INVALID_URL", "TTS endpoint URL is missing hostname.")

    host_clean = host.strip().lower().rstrip(".")
    if not host_clean:
        raise TtsError("SSRF_INVALID_URL", "TTS endpoint URL has empty hostname.")

    # Explicitly check port validity
    try:
        _ = parsed.port
    except ValueError as exc:
        raise TtsError("SSRF_INVALID_URL", f"Invalid port in URL: {exc}") from exc

    if scheme == "http":
        if not allow_local_http or not _is_loopback_host(host_clean):
            raise TtsError(
                "SSRF_BLOCKED",
                "Plaintext http:// is forbidden (only https:// or loopback with allow_local_http=True).",
            )
        return raw

    # https:// path: block local/internal hostnames unless allow_local_http explicitly permits loopback
    if host_clean in _BLOCKED_HOSTNAMES or any(
        host_clean.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES
    ):
        if allow_local_http and _is_loopback_host(host_clean):
            return raw
        raise TtsError("SSRF_BLOCKED", f"Blocked internal/local hostname: {host_clean!r}")

    # Direct IP literal check (IPv4 / IPv6)
    try:
        ip_obj = ipaddress.ip_address(host_clean)
        if _is_forbidden_ip(ip_obj):
            if allow_local_http and _is_loopback_host(host_clean):
                return raw
            raise TtsError("SSRF_BLOCKED", f"Blocked non-global IP literal: {host_clean!r}")
        return raw
    except ValueError:
        pass

    # Legacy/obfuscated numeric IPv4 literal check (e.g. 0x7f000001, 2130706433, 0177.0.0.1)
    try:
        packed = socket.inet_aton(host_clean)
        ip_v4 = ipaddress.IPv4Address(packed)
        if _is_forbidden_ip(ip_v4):
            if allow_local_http and ip_v4.is_loopback:
                return raw
            raise TtsError("SSRF_BLOCKED", f"Blocked obfuscated non-global IPv4: {host_clean!r}")
        return raw
    except OSError:
        pass

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host_clean, parsed.port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise TtsError("SSRF_DNS_FAILED", f"DNS resolution failed for {host_clean!r}: {exc}") from exc
        for info in infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            addr_str = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
            except ValueError:
                continue
            if _is_forbidden_ip(resolved_ip):
                if allow_local_http and resolved_ip.is_loopback:
                    continue
                raise TtsError(
                    "SSRF_BLOCKED",
                    f"Hostname {host_clean!r} resolved to non-global IP {addr_str!r}.",
                )

    return raw


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed HTTP redirect blocker to prevent SSRF via 3xx redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise TtsError("SSRF_REDIRECT_BLOCKED", f"HTTP {code} redirect blocked for TTS endpoint.")


class TtsProvider(ABC):
    """Abstract base class for KnowFlow Studio Stage 4 TTS providers."""

    name: str = "base"

    @abstractmethod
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
        """Synthesize a single chapter from its compiled `spoken` text."""
