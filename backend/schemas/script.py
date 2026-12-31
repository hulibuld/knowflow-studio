"""Stage 2 compiled script schemas (`02_script_compiled.json`, Pydantic v2)."""

from __future__ import annotations

import re
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PINYIN_RE = re.compile(r"^[a-z]{1,6}[1-5]$")


class PronOverrideSchema(BaseModel):
    """Provider-agnostic pronunciation override (`len(target) == len(syllables)`)."""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(..., min_length=1)
    syllables: List[str] = Field(..., min_length=1)
    source: Literal["inline", "lexicon"] = "lexicon"
    homophone_fallback: Optional[str] = None

    @field_validator("syllables")
    @classmethod
    def _validate_syllables(cls, values: List[str]) -> List[str]:
        normalized: List[str] = []
        for raw in values:
            syl = raw.strip().lower().replace("ü", "v").replace("u:", "v")
            if not _PINYIN_RE.match(syl):
                raise ValueError(
                    f"Invalid pinyin syllable {raw!r}; expected lowercase letters + tone 1-5 (e.g. chong2, lv3)."
                )
            normalized.append(syl)
        return normalized

    @model_validator(mode="after")
    def _check_lengths(self) -> "PronOverrideSchema":
        if len(self.target) != len(self.syllables):
            raise ValueError(
                f"PronOverride length mismatch: target={self.target!r} ({len(self.target)}) "
                f"!= syllables={self.syllables!r} ({len(self.syllables)})"
            )
        if self.homophone_fallback is not None and len(self.homophone_fallback) != len(self.target):
            raise ValueError(
                f"homophone_fallback length mismatch for {self.target!r}: {self.homophone_fallback!r}"
            )
        return self


class TNChangeSchema(BaseModel):
    """Audit log entry for a single TN expansion or `{{say:...}}` override."""

    model_config = ConfigDict(extra="forbid")

    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    original: str
    expanded: str
    rule: str


class TextSpanSchema(BaseModel):
    """Contiguous display <-> spoken mapping unit within a Beat."""

    model_config = ConfigDict(extra="forbid")

    span_id: str = Field(..., min_length=1)
    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    display_text: str
    spoken_text: str
    rule: str
    display_start: int = Field(..., ge=0)
    display_end: int = Field(..., ge=0)
    spoken_start: int = Field(..., ge=0)
    spoken_end: int = Field(..., ge=0)
    pron_override: Optional[PronOverrideSchema] = None

    @model_validator(mode="after")
    def _check_offsets(self) -> "TextSpanSchema":
        if self.display_end < self.display_start:
            raise ValueError("display_end must be >= display_start")
        if self.spoken_end < self.spoken_start:
            raise ValueError("spoken_end must be >= spoken_start")
        if (self.display_end - self.display_start) != len(self.display_text):
            raise ValueError(
                f"Span {self.span_id}: display_end - display_start ({self.display_end - self.display_start}) "
                f"!= len(display_text) ({len(self.display_text)})"
            )
        if (self.spoken_end - self.spoken_start) != len(self.spoken_text):
            raise ValueError(
                f"Span {self.span_id}: spoken_end - spoken_start ({self.spoken_end - self.spoken_start}) "
                f"!= len(spoken_text) ({len(self.spoken_text)})"
            )
        return self


class CompiledBeatSchema(BaseModel):
    """Single compiled Beat inside a Chapter (`(chapter_id, beat_id)` composite key)."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    raw_text: str = Field(..., min_length=1)
    display: str = Field(..., min_length=1)
    spoken: str = Field(..., min_length=1)
    est_dur_ms: int = Field(..., gt=0)
    allow_fast: bool = False
    spans: List[TextSpanSchema] = Field(..., min_length=1)
    pron_overrides: List[PronOverrideSchema] = Field(default_factory=list)
    tn_changes: List[TNChangeSchema] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_span_concat(self) -> "CompiledBeatSchema":
        if "".join(s.display_text for s in self.spans) != self.display:
            raise ValueError(f"Beat {self.beat_id}: spans display_text concatenation != display")
        if "".join(s.spoken_text for s in self.spans) != self.spoken:
            raise ValueError(f"Beat {self.beat_id}: spans spoken_text concatenation != spoken")
        disp_cursor = 0
        spok_cursor = 0
        for s in self.spans:
            if s.beat_id != self.beat_id:
                raise ValueError(f"Beat {self.beat_id}: span {s.span_id} beat_id mismatch ({s.beat_id})")
            if s.display_start != disp_cursor:
                raise ValueError(
                    f"Beat {self.beat_id}: span {s.span_id} non-contiguous display_start "
                    f"({s.display_start} != {disp_cursor})"
                )
            if s.spoken_start != spok_cursor:
                raise ValueError(
                    f"Beat {self.beat_id}: span {s.span_id} non-contiguous spoken_start "
                    f"({s.spoken_start} != {spok_cursor})"
                )
            disp_cursor = s.display_end
            spok_cursor = s.spoken_end
        return self


class CompiledChapterScriptSchema(BaseModel):
    """Chapter-level compiled script (minimum TTS synthesis unit, 15-40s)."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    title: str = ""
    audio_hash: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    est_total_dur_ms: int = Field(..., gt=0)
    beats: List[CompiledBeatSchema] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_unique_beat_ids_and_dur(self) -> "CompiledChapterScriptSchema":
        seen: set[str] = set()
        for b in self.beats:
            if b.chapter_id != self.chapter_id:
                raise ValueError(f"Beat {b.beat_id} chapter_id {b.chapter_id} != {self.chapter_id}")
            if b.beat_id in seen:
                raise ValueError(f"Duplicate beat_id {b.beat_id} in chapter {self.chapter_id}")
            seen.add(b.beat_id)
        expected_total = sum(b.est_dur_ms for b in self.beats)
        if self.est_total_dur_ms != expected_total:
            raise ValueError(
                f"Chapter {self.chapter_id}: est_total_dur_ms ({self.est_total_dur_ms}) "
                f"!= sum(beat.est_dur_ms) ({expected_total})"
            )
        return self


class ScriptCompiledArtifact(BaseModel):
    """Root schema for `02_script_compiled.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    source_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    chars_per_sec: float = Field(default=4.8, gt=1.0, le=10.0, allow_inf_nan=False)
    chapters: List[CompiledChapterScriptSchema] = Field(..., min_length=1)
    review_polyphones: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_chapters(self) -> "ScriptCompiledArtifact":
        seen: set[str] = set()
        for ch in self.chapters:
            if ch.chapter_id in seen:
                raise ValueError(f"Duplicate chapter_id {ch.chapter_id} in ScriptCompiledArtifact")
            seen.add(ch.chapter_id)
        return self
