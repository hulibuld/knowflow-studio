"""Stage 5 compiled timeline schemas (`05_timeline_compiled.json`, zero-overlap & cumulative frames)."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AlignedSpanSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    span_id: str = Field(..., min_length=1)
    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    display_text: str
    align_ref_text: str
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., ge=0)
    token_count: int = Field(..., ge=0)
    interpolated_token_count: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> "AlignedSpanSchema":
        if self.end_ms < self.start_ms:
            raise ValueError(f"Span {self.span_id}: end_ms < start_ms")
        if self.interpolated_token_count > self.token_count:
            raise ValueError(f"Span {self.span_id}: interpolated_token_count > token_count")
        return self


class SmartSubCueSchema(BaseModel):
    """Single SmartSub subtitle cue with conservative atomic overflow tracking."""

    model_config = ConfigDict(extra="forbid")

    cue_index: int = Field(..., ge=1)
    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., ge=0)
    lines: List[str] = Field(..., min_length=1, max_length=2)
    atomic_overflow: bool = False

    @model_validator(mode="after")
    def _check_times_and_lines(self) -> "SmartSubCueSchema":
        if self.end_ms < self.start_ms:
            raise ValueError(f"Cue {self.cue_index}: end_ms < start_ms")
        for idx, line in enumerate(self.lines):
            if not line.strip():
                raise ValueError(f"Cue {self.cue_index}: lines[{idx}] must not be blank")
        return self


class BeatTimelineSlotSchema(BaseModel):
    """Seamless beat slot with cumulative frame quantization & explicit breathing tail."""

    model_config = ConfigDict(extra="forbid")

    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    min_start_ms: int = Field(..., ge=0)
    max_end_ms: int = Field(..., ge=0)
    slot_start_ms: int = Field(..., ge=0)
    slot_end_ms: int = Field(..., ge=0)
    slot_dur_ms: int = Field(..., ge=0)
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    frame_count: int = Field(..., ge=0)
    breathing_tail_ms: int = Field(default=0, ge=0)
    breathing_tail_frames: int = Field(default=0, ge=0)
    max_subtitle_lines: Literal[1, 2] = 1

    @model_validator(mode="after")
    def _check_consistency(self) -> "BeatTimelineSlotSchema":
        if self.max_end_ms < self.min_start_ms:
            raise ValueError(f"Beat {self.beat_id}: max_end_ms < min_start_ms")
        if self.slot_end_ms < self.slot_start_ms:
            raise ValueError(f"Beat {self.beat_id}: slot_end_ms < slot_start_ms")
        if self.slot_dur_ms != self.slot_end_ms - self.slot_start_ms:
            raise ValueError(f"Beat {self.beat_id}: slot_dur_ms != slot_end_ms - slot_start_ms")
        if self.frame_count != self.end_frame - self.start_frame:
            raise ValueError(f"Beat {self.beat_id}: frame_count != end_frame - start_frame")
        if self.breathing_tail_ms > self.slot_dur_ms:
            raise ValueError(f"Beat {self.beat_id}: breathing_tail_ms > slot_dur_ms")
        if self.breathing_tail_frames > self.frame_count:
            raise ValueError(f"Beat {self.beat_id}: breathing_tail_frames > frame_count")
        return self


class ChapterTimelineSchema(BaseModel):
    """Chapter-level zero-overlap timeline contract (`sum(beat_slot_dur_ms) == chapter_slot_dur_ms`)."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    fps: int = Field(default=30, ge=24, le=60)
    chapter_audio_dur_ms: int = Field(..., gt=0)
    chapter_slot_dur_ms: int = Field(..., gt=0)
    breathing_tail_ms: int = Field(default=0, ge=0)
    breathing_tail_frames: int = Field(default=0, ge=0)
    lcs_match_ratio: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    interpolated_ratio: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    alignment_degraded: bool = False
    beats: List[BeatTimelineSlotSchema] = Field(..., min_length=1)
    aligned_spans: List[AlignedSpanSchema] = Field(default_factory=list)
    subtitles: List[SmartSubCueSchema] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_zero_overlap_and_frame_sum(self) -> "ChapterTimelineSchema":
        if self.chapter_slot_dur_ms < self.chapter_audio_dur_ms:
            raise ValueError("chapter_slot_dur_ms must be >= chapter_audio_dur_ms")
        if self.breathing_tail_ms != self.chapter_slot_dur_ms - self.chapter_audio_dur_ms:
            raise ValueError("breathing_tail_ms must equal chapter_slot_dur_ms - chapter_audio_dur_ms")

        expected_frames = round(self.chapter_slot_dur_ms * self.fps / 1000)
        audio_frames = round(self.chapter_audio_dur_ms * self.fps / 1000)
        expected_tail_frames = expected_frames - audio_frames
        if self.breathing_tail_frames != expected_tail_frames:
            raise ValueError(
                f"breathing_tail_frames ({self.breathing_tail_frames}) != "
                f"expected ({expected_tail_frames})"
            )

        if self.beats[0].slot_start_ms != 0:
            raise ValueError("First beat slot_start_ms must be 0")
        if self.beats[0].start_frame != 0:
            raise ValueError("First beat start_frame must be 0")

        beat_ids: set[str] = set()
        for idx, b in enumerate(self.beats):
            if b.beat_id in beat_ids:
                raise ValueError(f"Duplicate beat_id {b.beat_id} in chapter {self.chapter_id}")
            beat_ids.add(b.beat_id)

            if idx > 0:
                prev = self.beats[idx - 1]
                if b.slot_start_ms != prev.slot_end_ms:
                    raise ValueError(
                        f"Non-seamless boundary between {prev.beat_id} and {b.beat_id}"
                    )
                if b.start_frame != prev.end_frame:
                    raise ValueError(
                        f"Non-contiguous frames between {prev.beat_id} and {b.beat_id}"
                    )

            is_last = idx == len(self.beats) - 1
            if is_last:
                if b.breathing_tail_ms != self.breathing_tail_ms:
                    raise ValueError(
                        f"Last beat {b.beat_id} breathing_tail_ms ({b.breathing_tail_ms}) "
                        f"!= chapter breathing_tail_ms ({self.breathing_tail_ms})"
                    )
                if b.breathing_tail_frames != self.breathing_tail_frames:
                    raise ValueError(
                        f"Last beat {b.beat_id} breathing_tail_frames ({b.breathing_tail_frames}) "
                        f"!= chapter breathing_tail_frames ({self.breathing_tail_frames})"
                    )
            else:
                if b.breathing_tail_ms != 0 or b.breathing_tail_frames != 0:
                    raise ValueError(
                        f"Non-last beat {b.beat_id} must have breathing_tail_ms=0 and breathing_tail_frames=0"
                    )

        if sum(b.slot_dur_ms for b in self.beats) != self.chapter_slot_dur_ms:
            raise ValueError("sum(beat.slot_dur_ms) != chapter_slot_dur_ms")

        if sum(b.frame_count for b in self.beats) != expected_frames:
            raise ValueError(
                f"sum(beat.frame_count)={sum(b.frame_count for b in self.beats)} != expected_frames={expected_frames}"
            )

        for sp in self.aligned_spans:
            if sp.beat_id not in beat_ids:
                raise ValueError(
                    f"Aligned span {sp.span_id} references unknown beat_id {sp.beat_id!r}"
                )
            if sp.end_ms > self.chapter_slot_dur_ms:
                raise ValueError(
                    f"Aligned span {sp.span_id} end_ms ({sp.end_ms}) > chapter_slot_dur_ms ({self.chapter_slot_dur_ms})"
                )

        for cue in self.subtitles:
            if cue.beat_id not in beat_ids:
                raise ValueError(
                    f"Subtitle cue {cue.cue_index} references unknown beat_id {cue.beat_id!r}"
                )
            if cue.end_ms > self.chapter_slot_dur_ms:
                raise ValueError(
                    f"Subtitle cue {cue.cue_index} end_ms ({cue.end_ms}) > chapter_slot_dur_ms ({self.chapter_slot_dur_ms})"
                )
        return self


class TimelineCompiledArtifact(BaseModel):
    """Root schema for `05_timeline_compiled.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    fps: int = Field(default=30, ge=24, le=60)
    aligner_backend: Optional[str] = None
    dev_only: bool = False
    chapters: List[ChapterTimelineSchema] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_chapters_unique_and_fps(self) -> "TimelineCompiledArtifact":
        seen: set[str] = set()
        for ch in self.chapters:
            if ch.chapter_id in seen:
                raise ValueError(f"Duplicate chapter_id {ch.chapter_id} in TimelineCompiledArtifact")
            seen.add(ch.chapter_id)
            if ch.fps != self.fps:
                raise ValueError(
                    f"Chapter {ch.chapter_id} fps ({ch.fps}) != artifact fps ({self.fps})"
                )
        return self
