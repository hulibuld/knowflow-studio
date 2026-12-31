"""Fish Audio TTS formatter with span-scoped per-syllable tags and homophone fallback.

Official Fish Audio Chinese phoneme syntax:
  <|phoneme_start|>chong2<|phoneme_end|><|phoneme_start|>er3<|phoneme_end|>
- Strictly one syllable per tag pair, replacing the target hanzi.
- Span-scoped substitution: never uses global regex replace across the beat, so
  repeated words with different inline readings never collide or leak.
- Fallback mode: replaces ONLY pron_override spans with equal-length common
  Mandarin homophones and outputs matching per-span align_ref_text for Stage 5 LCS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional

from .tn import CompiledBeatScript, PronOverride

FishMode = Literal["phoneme_tags", "homophone_fallback"]
MissingFallbackPolicy = Literal["raise", "passthrough"]


@dataclass(frozen=True)
class FormattedTTSSpan:
    """Span-level TTS + Stage 5 alignment reference record."""

    span_id: str
    beat_id: str
    display_text: str
    spoken_text: str
    tts_text: str
    align_ref_text: str
    rule: str
    applied_override: Optional[str] = None


@dataclass(frozen=True)
class FormattedTTSBeat:
    """Beat-level formatted text + contiguous span records for TTS and Stage 5 alignment."""

    chapter_id: str
    beat_id: str
    mode: FishMode
    tts_text: str
    align_ref_text: str
    spans: List[FormattedTTSSpan]
    applied_overrides: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def build_fish_phoneme_tags(override: PronOverride) -> str:
    """Build official per-syllable Fish Audio phoneme tags for one override."""
    if not override.syllables or any(not s.strip() for s in override.syllables):
        raise ValueError(f"Empty syllables in PronOverride for {override.target!r}.")
    return "".join(f"<|phoneme_start|>{syl}<|phoneme_end|>" for syl in override.syllables)


def format_beat_for_fish(
    beat: CompiledBeatScript,
    *,
    mode: FishMode = "phoneme_tags",
    missing_fallback_policy: MissingFallbackPolicy = "raise",
) -> FormattedTTSBeat:
    """Format a compiled beat's spans for Fish Audio without global regex leakage."""
    if mode not in ("phoneme_tags", "homophone_fallback"):
        raise ValueError(f"Unsupported FishMode: {mode!r}")
    if missing_fallback_policy not in ("raise", "passthrough"):
        raise ValueError(f"Unsupported missing_fallback_policy: {missing_fallback_policy!r}")

    formatted_spans: List[FormattedTTSSpan] = []
    applied: List[str] = []
    warnings: List[str] = []

    for sp in beat.spans:
        ov = sp.pron_override
        if ov is None:
            formatted_spans.append(
                FormattedTTSSpan(
                    span_id=sp.span_id,
                    beat_id=sp.beat_id,
                    display_text=sp.display_text,
                    spoken_text=sp.spoken_text,
                    tts_text=sp.spoken_text,
                    align_ref_text=sp.spoken_text,
                    rule=sp.rule,
                )
            )
            continue

        if mode == "phoneme_tags":
            tts_txt = build_fish_phoneme_tags(ov)
            align_txt = sp.spoken_text
            tag = f"{ov.target}->{''.join(ov.syllables)}"
            applied.append(tag)
        else:
            if ov.homophone_fallback and ov.homophone_fallback.strip():
                tts_txt = ov.homophone_fallback
                align_txt = ov.homophone_fallback
                tag = f"{ov.target}->{ov.homophone_fallback}"
                applied.append(tag)
            elif missing_fallback_policy == "passthrough":
                tts_txt = sp.spoken_text
                align_txt = sp.spoken_text
                tag = None
                warnings.append(
                    f"HOMOPHONE_FALLBACK_MISSING: span={sp.span_id} target={ov.target!r}; passed through unchanged."
                )
            else:
                raise ValueError(
                    f"Missing homophone_fallback for {ov.target!r} (span {sp.span_id}) in "
                    "homophone_fallback mode. Provide {{pron:字|pin1|同音}} or add to lexicon/polyphones.yaml."
                )

        formatted_spans.append(
            FormattedTTSSpan(
                span_id=sp.span_id,
                beat_id=sp.beat_id,
                display_text=sp.display_text,
                spoken_text=sp.spoken_text,
                tts_text=tts_txt,
                align_ref_text=align_txt,
                rule=sp.rule,
                applied_override=tag,
            )
        )

    return FormattedTTSBeat(
        chapter_id=beat.chapter_id,
        beat_id=beat.beat_id,
        mode=mode,
        tts_text="".join(s.tts_text for s in formatted_spans),
        align_ref_text="".join(s.align_ref_text for s in formatted_spans),
        spans=formatted_spans,
        applied_overrides=applied,
        warnings=warnings,
    )
