"""Dev-only synthetic forced aligner adapter for offline Stage 5 contract verification."""

from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import List

from backend.providers.asr.base import AlignerResult, AlignerToken, AsrError

_ALIGN_TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9]+")


def _read_wav_duration_ms(wav_path: Path) -> int:
    if not wav_path.is_file():
        raise AsrError("ASR_AUDIO_MISSING", f"Audio file not found: {wav_path.name}")
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if frames <= 0 or rate <= 0:
                raise AsrError(
                    "ASR_AUDIO_INVALID",
                    f"Invalid WAV geometry in {wav_path.name}: frames={frames}, rate={rate}",
                )
            return max(1, int(round((frames / float(rate)) * 1000.0)))
    except AsrError:
        raise
    except Exception as exc:
        raise AsrError("ASR_AUDIO_INVALID", f"Failed to read WAV {wav_path.name}: {exc}") from exc


class SyntheticDevAlignerAdapter:
    """Offline dev-only forced aligner (strictly forbidden in `--prod` mode)."""

    name: str = "synthetic_dev"
    model: str = "synthetic-dev-proportional-v1"

    def align_chapter(
        self,
        wav_path: Path,
        align_ref_text: str,
        *,
        language: str = "zh",
        prod: bool = False,
    ) -> AlignerResult:
        del language
        if prod:
            raise AsrError(
                "SYNTHETIC_ALIGNER_FORBIDDEN_IN_PROD",
                "SyntheticDevAlignerAdapter is strictly dev-only and forbidden when --prod is enabled.",
            )
        if not (align_ref_text or "").strip():
            raise AsrError("ASR_EMPTY_REF_TEXT", "align_ref_text must not be empty.")

        dur_ms = _read_wav_duration_ms(Path(wav_path))
        pieces = _ALIGN_TOKEN_RE.findall(align_ref_text)
        if not pieces:
            raise AsrError("ASR_EMPTY_REF_TEXT", "align_ref_text contains zero alignable tokens.")

        lead_ms = min(80, dur_ms // 20)
        tail_ms = min(80, dur_ms // 20)
        usable_ms = max(1, dur_ms - lead_ms - tail_ms)
        total_weight = sum(len(p) for p in pieces)

        tokens: List[AlignerToken] = []
        acc = 0
        for piece in pieces:
            w = len(piece)
            s_ms = lead_ms + round(usable_ms * acc / total_weight)
            acc += w
            e_ms = lead_ms + round(usable_ms * acc / total_weight)
            tokens.append(
                AlignerToken(
                    text=piece,
                    start_ms=max(0, min(dur_ms, s_ms)),
                    end_ms=max(max(0, min(dur_ms, s_ms)), min(dur_ms, e_ms)),
                )
            )

        return AlignerResult(
            provider=self.name,
            model=self.model,
            tokens=tokens,
            cost_usd=0.0,
            warnings=["DEV_SYNTHETIC_ALIGNER_USED: proportional synthetic alignment (dev-only)."],
        )
