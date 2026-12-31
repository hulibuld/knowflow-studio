"""Dev-only Edge TTS adapter (`EdgeTtsAdapter`). Strictly forbidden in `--prod`."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from backend.core.telemetry import CostGuard
from backend.schemas.script import CompiledChapterScriptSchema

from .base import (
    PronStrategy,
    TtsError,
    TtsProvider,
    TtsResult,
    build_chapter_tts_text,
)

DEFAULT_EDGE_VOICE = "zh-CN-XiaoxiaoNeural"
_EDGE_VOICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_EDGE_RATE_RE = re.compile(r"^[+-]\d{1,3}%$")


def _validate_edge_voice(voice_id: str) -> str:
    v = str(voice_id or "").strip()
    if not _EDGE_VOICE_RE.match(v):
        raise TtsError("TTS_INVALID_VOICE_ID", f"Invalid Edge TTS voice_id: {voice_id!r}")
    return v


def _validate_edge_rate(rate: str) -> str:
    r = str(rate or "").strip()
    if not _EDGE_RATE_RE.match(r):
        raise TtsError("TTS_INVALID_RATE", f"Invalid Edge TTS rate (expected e.g. '+0%', '-10%'): {rate!r}")
    return r
EdgeSynthFn = Callable[[str, str, str], bytes]


class EdgeTtsAdapter(TtsProvider):
    """Dev-only Edge TTS provider.

    Hard invariants:
    1. `--prod` ALWAYS raises `EDGE_TTS_FORBIDDEN_IN_PROD`.
    2. Strictly feeds TN-normalized `spoken` text (NEVER `display`).
    3. Ignores `pron_override` and emits `DEV_POLYPHONE_BYPASSED` whenever any Beat has overrides.
    """

    name = "edge_tts"

    def __init__(
        self,
        *,
        default_voice: str = DEFAULT_EDGE_VOICE,
        rate: str = "+0%",
        cost_guard: Optional[CostGuard] = None,
        synth_fn: Optional[EdgeSynthFn] = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.default_voice = _validate_edge_voice(default_voice or DEFAULT_EDGE_VOICE)
        self.rate = _validate_edge_rate(rate or "+0%")
        self.cost_guard = cost_guard
        self._synth_fn = synth_fn or self._default_cli_synth
        self.timeout_s = float(timeout_s)

    def _default_cli_synth(self, text: str, voice_id: str, rate: str) -> bytes:
        edge_bin = shutil.which("edge-tts")
        if not edge_bin:
            raise TtsError(
                "EDGE_TTS_NOT_INSTALLED",
                "edge-tts CLI is not installed in PATH. Install `edge-tts` for dev preview or use FishAudioAdapter.",
            )
        with tempfile.TemporaryDirectory(prefix="knowflow_edge_tts_") as td:
            td_path = Path(td)
            txt_file = td_path / "input.txt"
            out_file = td_path / "out.mp3"
            txt_file.write_text(text, encoding="utf-8")
            safe_voice = _validate_edge_voice(voice_id)
            safe_rate = _validate_edge_rate(rate)
            cmd = [
                edge_bin,
                f"--voice={safe_voice}",
                f"--rate={safe_rate}",
                f"--file={txt_file}",
                f"--write-media={out_file}",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TtsError("EDGE_TTS_TIMEOUT", f"edge-tts timed out after {self.timeout_s}s.") from exc
            if proc.returncode != 0 or not out_file.is_file():
                err = (proc.stderr or proc.stdout or "").strip()[:400]
                raise TtsError("EDGE_TTS_FAILED", f"edge-tts exited with {proc.returncode}: {err}")
            return out_file.read_bytes()

    def synthesize_chapter(
        self,
        chapter: CompiledChapterScriptSchema,
        *,
        voice_id: str = "",
        prod: bool = False,
        pron_strategy: Optional[PronStrategy] = None,
        ref_audio_path: Optional[Path] = None,
        ref_text: Optional[str] = None,
    ) -> TtsResult:
        del pron_strategy, ref_text
        if prod:
            raise TtsError(
                "EDGE_TTS_FORBIDDEN_IN_PROD",
                "EdgeTtsAdapter is strictly dev-only and forbidden when --prod is enabled.",
            )
        if ref_audio_path is not None:
            raise TtsError(
                "EDGE_TTS_NO_VOICE_CLONING",
                "EdgeTtsAdapter does not support custom --ref-audio voice cloning.",
            )

        vid = _validate_edge_voice(voice_id or self.default_voice)

        # Always pron_strategy="none": uses spoken text only and emits DEV_POLYPHONE_BYPASSED if needed
        synthesized_text, warnings = build_chapter_tts_text(chapter, pron_strategy="none")
        audio_bytes = self._synth_fn(synthesized_text, vid, self.rate)
        if not audio_bytes:
            raise TtsError(
                "TTS_EMPTY_AUDIO",
                f"EdgeTtsAdapter returned empty audio for chapter {chapter.chapter_id}.",
            )

        if self.cost_guard is not None:
            self.cost_guard.record_actual(
                category="tts",
                operation=f"s4_voice_{chapter.chapter_id}",
                provider=self.name,
                model="edge-tts-dev",
                actual_usd=0.0,
                estimated_usd=0.0,
                input_units=len(synthesized_text.encode("utf-8")),
                output_units=len(audio_bytes),
                unit_type="utf8_bytes",
            )

        audio_fmt = "wav" if audio_bytes[:4] == b"RIFF" else "mp3"
        return TtsResult(
            provider=self.name,
            model="edge-tts-dev",
            voice_id=vid,
            audio_bytes=audio_bytes,
            audio_format=audio_fmt,
            synthesized_text=synthesized_text,
            pron_strategy_used="none",
            cost_usd=0.0,
            warnings=warnings,
        )
