"""Global named Scrubber for logs, `telemetry.json`, and exception tracebacks.

Mandatory redaction checklist (Blueprint v3.4):
1. API keys / Bearer, Basic & Digest tokens / `Authorization` & `x-api-key` headers / URL userinfo & query tokens
2. `voice_id` values (both explicit registered values and key=value / JSON patterns)
3. Absolute paths containing local usernames (`/Users/<user>/...`, `/home/<user>/...`, `C:\\Users\\<user>\\...` -> `~/...`)
4. User-registered custom private transcript snippets
"""

from __future__ import annotations

import os
import re
import traceback
from pathlib import Path
from typing import Any, Iterable, List, Optional, Set

_MIN_REGISTERED_SECRET_LEN = 6

_URL_USERINFO_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)([^/\s'\",;}{@]+@)")
_DIGEST_AUTH_RE = re.compile(
    r"(?i)(['\"]?authorization['\"]?\s*[:=]\s*['\"]?digest\s+)([^\r\n}]+)"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)(['\"]?authorization['\"]?\s*[:=]\s*['\"]?(?:(?:bearer|basic|token)\s+)?)([^\s'\",;}{]+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)([^\s'\",;}{]+)")
# Explicit credential keys always redact any value
_EXPLICIT_CRED_KV_RE = re.compile(
    r"(?i)((?:(?<![A-Za-z0-9_-])['\"]?(?:x-api-key|api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|client[_-]?secret|private[_-]?key|fish[_-]?api[_-]?key|openai[_-]?api[_-]?key)['\"]?|(?:^|(?<=[\s?&;,]))['\"]?(?:secret|password)['\"]?)\s*[:=]\s*['\"]?)([^\s'\",;}{&#]+)"
)
# URL query parameters ?token=... / &key=... always redact
_URL_QUERY_TOKEN_RE = re.compile(r"(?i)((?<=[?&])(?:token|key)=)([^\s'\",;}{&#]+)")
# Bare `key=` / `token=` in logs only redact credential-like ASCII strings >= 12 chars
# (prevents mangling normal log fields like `key=ch01_b01` or `token=的`)
_BARE_LONG_TOKEN_KV_RE = re.compile(
    r"(?i)((?:^|(?<=[\s;,]))['\"]?(?:token|key)['\"]?\s*[:=]\s*['\"]?)([A-Za-z0-9_./+-]{12,})"
)
_SK_TOKEN_RE = re.compile(
    r"(?:sk-(?:proj|live|test)-[A-Za-z0-9_-]{12,}|(?<![A-Za-z0-9-])sk-[A-Za-z0-9_-]{12,}|sk(?:%2D|-)(?:proj|live|test)(?:%2D|-)[A-Za-z0-9_%-]{12,}|(?<![A-Za-z0-9-])sk(?:%2D|-)[A-Za-z0-9_%-]{12,})"
)
_VOICE_ID_KV_RE = re.compile(
    r"(?i)((?:['\"]?voice_id['\"]?|['\"]?reference_id['\"]?)\s*[:=]\s*['\"]?)([^\s'\",;}{&#]+)"
)

# Local user home path patterns -> ~/ (supports raw and JSON-escaped Windows backslashes)
_POSIX_HOME_PATH_RE = re.compile(r"(?:/Users|/home)/[^/\s'\",;:}{]+(?=/|[\s'\",;:}{]|$)")
_WIN_HOME_PATH_RE = re.compile(r"[A-Za-z]:\\{1,4}Users\\{1,4}[^\\\s'\",;:}{]+(?=\\|[\s'\",;:}{]|$)")

_SENSITIVE_DICT_KEYS = frozenset(
    {
        "authorization",
        "proxy_authorization",
        "api_key",
        "apikey",
        "x_api_key",
        "bearer_token",
        "access_token",
        "auth_token",
        "token",
        "secret",
        "secret_key",
        "client_secret",
        "private_key",
        "password",
        "cookie",
        "set_cookie",
        "voice_id",
        "reference_id",
        "fish_api_key",
        "openai_api_key",
    }
)


class Scrubber:
    """Deterministic text, structured-object, and traceback scrubber."""

    def __init__(
        self,
        *,
        secrets: Optional[Iterable[str]] = None,
        voice_ids: Optional[Iterable[str]] = None,
        private_snippets: Optional[Iterable[str]] = None,
        home_dir: Optional[Path | str] = None,
    ) -> None:
        self._secrets: List[str] = []
        self._voice_ids: List[str] = []
        self._private_snippets: List[str] = []
        self._home_str: str = str(Path(home_dir).expanduser()) if home_dir else str(Path.home())

        if secrets:
            for s in secrets:
                self.register_secret(s)
        if voice_ids:
            for v in voice_ids:
                self.register_voice_id(v)
        if private_snippets:
            for p in private_snippets:
                self.register_private_snippet(p)

    def register_secret(self, secret: str) -> None:
        s = secret.strip()
        if len(s) < _MIN_REGISTERED_SECRET_LEN:
            return
        if s not in self._secrets:
            self._secrets.append(s)
            self._secrets.sort(key=len, reverse=True)

    def register_voice_id(self, voice_id: str) -> None:
        v = voice_id.strip()
        if v and v not in self._voice_ids:
            self._voice_ids.append(v)
            self._voice_ids.sort(key=len, reverse=True)

    def register_private_snippet(self, snippet: str) -> None:
        p = snippet.strip()
        if p and p not in self._private_snippets:
            self._private_snippets.append(p)
            self._private_snippets.sort(key=len, reverse=True)

    def scrub_text(self, text: str) -> str:
        """Redact all secrets, voice IDs, user home paths, and private snippets from text."""
        if not text:
            return text
        out = text

        # 1. Exact registered secrets, voice IDs, and private snippets first (longest-first)
        for sec in self._secrets:
            out = out.replace(sec, "[REDACTED_SECRET]")
        for vid in self._voice_ids:
            out = out.replace(vid, "[REDACTED_VOICE_ID]")
        for snip in self._private_snippets:
            out = out.replace(snip, "[REDACTED_PRIVATE]")

        # 2. Current user's exact home dir (handles non-standard home locations too)
        if self._home_str and len(self._home_str) > 1:
            out = out.replace(self._home_str, "~")
            posix_home = self._home_str.replace("\\", "/")
            if posix_home != self._home_str:
                out = out.replace(posix_home, "~")

        # 3. Generic POSIX / Windows home paths containing usernames
        out = _POSIX_HOME_PATH_RE.sub("~", out)
        out = _WIN_HOME_PATH_RE.sub("~", out)

        # 4. URL userinfo, header / key=value / query / token regexes
        out = _URL_USERINFO_RE.sub(r"\1[REDACTED_USERINFO]@", out)
        out = _DIGEST_AUTH_RE.sub(r"\1[REDACTED_TOKEN]", out)
        out = _AUTH_HEADER_RE.sub(r"\1[REDACTED_TOKEN]", out)
        out = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", out)
        out = _EXPLICIT_CRED_KV_RE.sub(r"\1[REDACTED_KEY]", out)
        out = _URL_QUERY_TOKEN_RE.sub(r"\1[REDACTED_KEY]", out)
        out = _BARE_LONG_TOKEN_KV_RE.sub(r"\1[REDACTED_KEY]", out)
        out = _SK_TOKEN_RE.sub("[REDACTED_KEY]", out)
        out = _VOICE_ID_KV_RE.sub(r"\1[REDACTED_VOICE_ID]", out)
        return out

    def scrub_obj(self, obj: Any, _seen: Optional[Set[int]] = None) -> Any:
        """Recursively scrub dicts, lists, tuples, sets, Paths, and strings (cycle-safe)."""
        if isinstance(obj, str):
            return self.scrub_text(obj)
        if isinstance(obj, Path):
            return self.scrub_text(str(obj))

        if isinstance(obj, (dict, list, tuple, set, frozenset)):
            seen = _seen if _seen is not None else set()
            obj_id = id(obj)
            if obj_id in seen:
                return "[CIRCULAR_REF]"
            seen.add(obj_id)
            try:
                if isinstance(obj, dict):
                    cleaned: dict[Any, Any] = {}
                    for k, v in obj.items():
                        k_norm = str(k).strip().lower().replace("-", "_")
                        if k_norm in _SENSITIVE_DICT_KEYS:
                            cleaned[k] = (
                                "[REDACTED_VOICE_ID]"
                                if k_norm in ("voice_id", "reference_id")
                                else "[REDACTED_SECRET]"
                            )
                        else:
                            cleaned[k] = self.scrub_obj(v, seen)
                    return cleaned
                if isinstance(obj, list):
                    return [self.scrub_obj(x, seen) for x in obj]
                if isinstance(obj, tuple):
                    return tuple(self.scrub_obj(x, seen) for x in obj)
                if isinstance(obj, set):
                    return {self.scrub_obj(x, seen) for x in obj}
                return frozenset(self.scrub_obj(x, seen) for x in obj)
            finally:
                seen.discard(obj_id)

        return obj

    def scrub_exception(self, exc: BaseException) -> str:
        """Format and scrub a full exception traceback."""
        raw = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        return self.scrub_text(raw)


def build_default_scrubber(
    *,
    extra_secrets: Optional[Iterable[str]] = None,
    voice_ids: Optional[Iterable[str]] = None,
    private_snippets: Optional[Iterable[str]] = None,
) -> Scrubber:
    """Create a Scrubber pre-populated with common API key env vars if set."""
    env_secrets = [
        val
        for name in (
            "OPENAI_API_KEY",
            "FISH_API_KEY",
            "FISH_AUDIO_API_KEY",
            "ALIGNER_BEARER_TOKEN",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
        )
        if (val := os.environ.get(name))
    ]
    all_secrets = list(env_secrets)
    if extra_secrets:
        all_secrets.extend(extra_secrets)
    return Scrubber(
        secrets=all_secrets,
        voice_ids=voice_ids,
        private_snippets=private_snippets,
    )
