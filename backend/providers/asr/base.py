"""Base protocol, token dataclass, SSRF endpoint guard, and secret scrubber for Stage 5 ASR/Aligner."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import List, Protocol, Sequence, runtime_checkable
import urllib.request
from urllib.parse import urlparse

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata.goog",
        "169.254.169.254",
    }
)


class AsrError(RuntimeError):
    """Structured ASR / Forced-Aligner provider error."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class AlignerToken:
    """Single timestamped token returned by a forced aligner."""

    text: str
    start_ms: int
    end_ms: int


@runtime_checkable
class AsrAlignerProvider(Protocol):
    """Provider-agnostic Stage 5 forced-alignment interface."""

    name: str
    model: str

    def align_chapter(
        self,
        wav_path: Path,
        align_ref_text: str,
        *,
        language: str = "zh",
        prod: bool = False,
    ) -> TupleResult:  # pragma: no cover - Protocol stub
        ...


@dataclass(frozen=True)
class AlignerResult:
    """Result returned by a Stage 5 forced-aligner call."""

    provider: str
    model: str
    tokens: List[AlignerToken]
    cost_usd: float = 0.0
    warnings: List[str] = ()  # type: ignore[assignment]


TupleResult = AlignerResult


def scrub_asr_secret(text: str, secrets: Sequence[str] = ()) -> str:
    """Redact API keys and Bearer tokens from error messages and logs."""
    out = text or ""
    for secret in secrets:
        s = (secret or "").strip()
        if len(s) >= 4:
            out = out.replace(s, "[REDACTED]")
    return out


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, *, allow_loopback: bool) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if ip_obj.is_loopback:
        return not allow_loopback
    return (
        ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or (not ip_obj.is_global)
    )


def validate_asr_endpoint_url(url: str, *, allow_local_http: bool = False, resolve_dns: bool = False) -> str:
    """Validate an ASR/Aligner endpoint URL against SSRF, private IPs, metadata, and embedded creds."""
    raw = (url or "").strip()
    if not raw or any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise AsrError("ASR_INVALID_ENDPOINT", "ASR endpoint URL is empty or contains control characters.")

    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("https", "http"):
        raise AsrError("ASR_INVALID_ENDPOINT", f"Unsupported ASR URL scheme: {scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise AsrError("ASR_INVALID_ENDPOINT", "ASR endpoint URL must not embed credentials.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise AsrError("ASR_INVALID_ENDPOINT", "ASR endpoint URL is missing a hostname.")

    # Reject hex/octal/integer/shorthand IPv4 obfuscation forms (e.g., 0x7f000001, 2130706433, 0177.0.0.1, 127.1)
    if host.isdigit() or host.startswith("0x"):
        raise AsrError("ASR_SSRF_BLOCKED", f"Obfuscated numeric host is blocked: {host!r}")
    try:
        packed_v4 = socket.inet_aton(host)
        canonical_v4 = str(ipaddress.IPv4Address(packed_v4))
        if host != canonical_v4:
            raise AsrError("ASR_SSRF_BLOCKED", f"Non-canonical numeric IPv4 host is blocked: {host!r}")
    except OSError:
        pass
    parts = host.split(".")
    if 1 <= len(parts) <= 4 and all(p and (p.isdigit() or p.startswith("0x")) for p in parts):
        if len(parts) != 4 or any(len(p) > 1 and p.startswith("0") for p in parts):
            raise AsrError("ASR_SSRF_BLOCKED", f"Non-canonical numeric IPv4 host is blocked: {host!r}")

    is_ip_literal = False
    try:
        ip_obj = ipaddress.ip_address(host)
        is_ip_literal = True
    except ValueError:
        ip_obj = None

    if scheme == "http":
        if not allow_local_http:
            raise AsrError("ASR_INSECURE_HTTP", "HTTP ASR endpoint requires explicit --allow-local-http.")
        if is_ip_literal:
            assert ip_obj is not None
            if not ip_obj.is_loopback:
                raise AsrError("ASR_SSRF_BLOCKED", f"Local HTTP is only allowed for loopback, got {host!r}")
        elif host != "localhost":
            raise AsrError("ASR_SSRF_BLOCKED", f"Local HTTP is only allowed for localhost/loopback, got {host!r}")
        return raw

    # HTTPS checks
    if is_ip_literal:
        assert ip_obj is not None
        if _is_blocked_ip(ip_obj, allow_loopback=allow_local_http):
            raise AsrError("ASR_SSRF_BLOCKED", f"ASR endpoint IP is blocked: {host!r}")
        return raw

    if host in _BLOCKED_HOSTNAMES or host.endswith(".internal") or host.endswith(".local"):
        if not (allow_local_http and host == "localhost"):
            raise AsrError("ASR_SSRF_BLOCKED", f"ASR endpoint hostname is blocked: {host!r}")

    # DNS resolution guard: fail-closed when resolve_dns=True (before live socket open)
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        for info in infos:
            addr_str = str(info[4][0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
                if _is_blocked_ip(resolved_ip, allow_loopback=allow_local_http):
                    raise AsrError(
                        "ASR_SSRF_BLOCKED",
                        f"ASR endpoint {host!r} resolved to blocked IP {addr_str}.",
                    )
            except ValueError:
                continue
    except AsrError:
        raise
    except OSError as exc:
        if resolve_dns:
            raise AsrError(
                "ASR_DNS_FAILED",
                f"DNS resolution failed for ASR endpoint {host!r}: {exc}",
            ) from exc

    return raw


class AsrNoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed HTTP redirect blocker to prevent SSRF via 3xx redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise AsrError("ASR_REDIRECT_BLOCKED", f"HTTP {code} redirect blocked for ASR endpoint.")
