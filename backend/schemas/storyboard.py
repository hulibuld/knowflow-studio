"""Stage 3 compiled storyboard schemas & 5+1 primitive hard budgets (`03_storyboard_compiled.json`)."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator


def _check_single_line_text(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank or whitespace-only")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{field_name} must not contain control characters or newlines")
    return value


def _check_multiline_text(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank or whitespace-only")
    if any((ord(c) < 32 and c != "\n") or ord(c) == 127 for c in value):
        raise ValueError(f"{field_name} must not contain unsafe control characters")
    return value


class PrimitiveType(str, Enum):
    EDITORIAL_CARD = "editorial_card"
    TIMELINE_CYCLE = "timeline_cycle"
    SPLIT_COMPARE = "split_compare"
    DATA_CHART = "data_chart"
    EVIDENCE_DOC = "evidence_doc"
    MEDIA_STAGE = "media_stage"


class EditorialCardPayload(BaseModel):
    """`editorial_card`: title <= 14 chars, bullets <= 3 items x <= 24 chars."""

    model_config = ConfigDict(extra="forbid")

    primitive: Literal[PrimitiveType.EDITORIAL_CARD] = PrimitiveType.EDITORIAL_CARD
    title: str = Field(..., min_length=1, max_length=14)
    subtitle: Optional[str] = Field(default=None, max_length=24)
    bullets: List[str] = Field(..., min_length=1, max_length=3)

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _check_single_line_text(v, "editorial_card.title")

    @field_validator("subtitle")
    @classmethod
    def _val_subtitle(cls, v: Optional[str]) -> Optional[str]:
        return None if v is None else _check_single_line_text(v, "editorial_card.subtitle")

    @model_validator(mode="after")
    def _check_bullet_lengths(self) -> "EditorialCardPayload":
        for idx, b in enumerate(self.bullets):
            _check_single_line_text(b, f"editorial_card.bullets[{idx}]")
            if len(b) > 24:
                raise ValueError(
                    f"editorial_card bullet[{idx}] exceeds 24-char budget ({len(b)} chars): {b!r}"
                )
        return self


class TimelineNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., min_length=1, max_length=12)
    title: str = Field(..., min_length=1, max_length=16)
    detail: Optional[str] = Field(default=None, max_length=24)

    @field_validator("label")
    @classmethod
    def _val_label(cls, v: str) -> str:
        return _check_single_line_text(v, "timeline_node.label")

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _check_single_line_text(v, "timeline_node.title")

    @field_validator("detail")
    @classmethod
    def _val_detail(cls, v: Optional[str]) -> Optional[str]:
        return None if v is None else _check_single_line_text(v, "timeline_node.detail")


class TimelineCyclePayload(BaseModel):
    """`timeline_cycle`: <= 5 nodes."""

    model_config = ConfigDict(extra="forbid")

    primitive: Literal[PrimitiveType.TIMELINE_CYCLE] = PrimitiveType.TIMELINE_CYCLE
    title: str = Field(..., min_length=1, max_length=16)
    nodes: List[TimelineNode] = Field(..., min_length=2, max_length=5)

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _check_single_line_text(v, "timeline_cycle.title")


class SplitComparePayload(BaseModel):
    """`split_compare`: left <= 3 items, right <= 3 items."""

    model_config = ConfigDict(extra="forbid")

    primitive: Literal[PrimitiveType.SPLIT_COMPARE] = PrimitiveType.SPLIT_COMPARE
    title: str = Field(..., min_length=1, max_length=16)
    left_heading: str = Field(..., min_length=1, max_length=12)
    right_heading: str = Field(..., min_length=1, max_length=12)
    left_items: List[str] = Field(..., min_length=1, max_length=3)
    right_items: List[str] = Field(..., min_length=1, max_length=3)

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _check_single_line_text(v, "split_compare.title")

    @field_validator("left_heading")
    @classmethod
    def _val_left_heading(cls, v: str) -> str:
        return _check_single_line_text(v, "split_compare.left_heading")

    @field_validator("right_heading")
    @classmethod
    def _val_right_heading(cls, v: str) -> str:
        return _check_single_line_text(v, "split_compare.right_heading")

    @model_validator(mode="after")
    def _check_side_lengths(self) -> "SplitComparePayload":
        for side_name, items in (("left_items", self.left_items), ("right_items", self.right_items)):
            for idx, item in enumerate(items):
                _check_single_line_text(item, f"split_compare.{side_name}[{idx}]")
                if len(item) > 24:
                    raise ValueError(
                        f"split_compare {side_name}[{idx}] exceeds 24-char budget ({len(item)} chars)"
                    )
        return self


class DataSeriesPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., min_length=1, max_length=16)
    value: float = Field(..., allow_inf_nan=False)

    @field_validator("label")
    @classmethod
    def _val_label(cls, v: str) -> str:
        return _check_single_line_text(v, "data_series_point.label")


class DataChartPayload(BaseModel):
    """`data_chart`: grounded via `source_quotes` + optional `unit_scale`, or explicit `is_illustrative`."""

    model_config = ConfigDict(extra="forbid")

    primitive: Literal[PrimitiveType.DATA_CHART] = PrimitiveType.DATA_CHART
    chart_type: Literal["bar", "line", "area"] = "bar"
    title: str = Field(..., min_length=1, max_length=18)
    unit_label: str = Field(default="", max_length=12)
    unit_scale: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    is_illustrative: bool = False
    source_quotes: List[str] = Field(default_factory=list)
    points: List[DataSeriesPoint] = Field(..., min_length=2, max_length=8)

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _check_single_line_text(v, "data_chart.title")

    @field_validator("unit_label")
    @classmethod
    def _val_unit_label(cls, v: str) -> str:
        if v and any(ord(c) < 32 or ord(c) == 127 for c in v):
            raise ValueError("data_chart.unit_label must not contain control characters")
        return v

    @model_validator(mode="after")
    def _check_grounding_requirement(self) -> "DataChartPayload":
        for idx, q in enumerate(self.source_quotes):
            _check_multiline_text(q, f"data_chart.source_quotes[{idx}]")
        if not self.is_illustrative and not self.source_quotes:
            raise ValueError(
                "data_chart must provide non-empty source_quotes unless is_illustrative=True"
            )
        return self


class EvidenceDocPayload(BaseModel):
    """`evidence_doc`: verbatim quote_body explicitly exempted from 3-gram Containment gate."""

    model_config = ConfigDict(extra="forbid")

    primitive: Literal[PrimitiveType.EVIDENCE_DOC] = PrimitiveType.EVIDENCE_DOC
    source_title: str = Field(..., min_length=1, max_length=28)
    quote_body: str = Field(..., min_length=1, max_length=140)
    citation_note: Optional[str] = Field(default=None, max_length=32)

    @field_validator("source_title")
    @classmethod
    def _val_source_title(cls, v: str) -> str:
        return _check_single_line_text(v, "evidence_doc.source_title")

    @field_validator("quote_body")
    @classmethod
    def _val_quote_body(cls, v: str) -> str:
        return _check_multiline_text(v, "evidence_doc.quote_body")

    @field_validator("citation_note")
    @classmethod
    def _val_citation_note(cls, v: Optional[str]) -> Optional[str]:
        return None if v is None else _check_single_line_text(v, "evidence_doc.citation_note")


class MediaStagePayload(BaseModel):
    """`media_stage`: displays local project asset (`assets/...`) with optional caption."""

    model_config = ConfigDict(extra="forbid")

    primitive: Literal[PrimitiveType.MEDIA_STAGE] = PrimitiveType.MEDIA_STAGE
    asset_id: str = Field(..., min_length=1)
    caption: Optional[str] = Field(default=None, max_length=28)
    fit: Literal["contain", "cover"] = "contain"

    @field_validator("asset_id")
    @classmethod
    def _val_asset_id(cls, v: str) -> str:
        return _check_single_line_text(v, "media_stage.asset_id")

    @field_validator("caption")
    @classmethod
    def _val_caption(cls, v: Optional[str]) -> Optional[str]:
        return None if v is None else _check_single_line_text(v, "media_stage.caption")


PrimitivePayload = Annotated[
    Union[
        EditorialCardPayload,
        TimelineCyclePayload,
        SplitComparePayload,
        DataChartPayload,
        EvidenceDocPayload,
        MediaStagePayload,
    ],
    Field(discriminator="primitive"),
]


class BeatStoryboardSchema(BaseModel):
    """Single Beat storyboard entry bound by composite key `(chapter_id, beat_id)`."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    primitive_min_dur_ms: int = Field(default=3000, ge=500, le=15000)
    variant: Optional[str] = Field(default=None, pattern=r"^[a-z0-9_]{1,48}$")
    approved: StrictBool = False
    protected: StrictBool = False
    payload: PrimitivePayload
    sfx_cue: Optional[str] = None


class ChapterStoryboardSchema(BaseModel):
    """Chapter-level compiled storyboard carrying `visual_hash`."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    visual_hash: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    theme_id: str = "editorial_light"
    beats: List[BeatStoryboardSchema] = Field(..., min_length=1)

    @field_validator("theme_id")
    @classmethod
    def _val_theme_id(cls, v: str) -> str:
        return _check_single_line_text(v, "chapter.theme_id")

    @model_validator(mode="after")
    def _check_unique_beats(self) -> "ChapterStoryboardSchema":
        seen: set[str] = set()
        for b in self.beats:
            if b.chapter_id != self.chapter_id:
                raise ValueError(f"Storyboard beat {b.beat_id} chapter_id mismatch")
            if b.beat_id in seen:
                raise ValueError(f"Duplicate storyboard beat {b.beat_id} in {self.chapter_id}")
            seen.add(b.beat_id)
        return self


class StoryboardCompiledArtifact(BaseModel):
    """Root schema for `03_storyboard_compiled.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    source_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    chapters: List[ChapterStoryboardSchema] = Field(..., min_length=1)
    illustrative_chart_ratio: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_chapters(self) -> "StoryboardCompiledArtifact":
        seen: set[str] = set()
        for ch in self.chapters:
            if ch.chapter_id in seen:
                raise ValueError(
                    f"Duplicate chapter_id {ch.chapter_id} in StoryboardCompiledArtifact"
                )
            seen.add(ch.chapter_id)
        return self
