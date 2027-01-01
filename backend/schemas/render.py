"""Stage 6a render manifest schemas (`06_render_manifest.json`) and layout QA contracts."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LayoutBoxSchema(BaseModel):
    """Axis-aligned bounding box in rendered canvas pixels."""

    model_config = ConfigDict(extra="forbid")

    x: float = Field(..., allow_inf_nan=False)
    y: float = Field(..., allow_inf_nan=False)
    width: float = Field(..., ge=0.0, allow_inf_nan=False)
    height: float = Field(..., ge=0.0, allow_inf_nan=False)

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height


class FrameLayoutCheckSchema(BaseModel):
    """Single check-frame DOM/geometric layout verification record."""

    model_config = ConfigDict(extra="forbid")

    frame_index: int = Field(..., ge=0)
    ok: bool = True
    overflow_x_px: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    overflow_y_px: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    safe_zone_collision: bool = False
    ai_badge_collision: bool = False
    missing_glyphs: bool = False
    fonts_ready: bool = True
    reasons: List[str] = Field(default_factory=list)


class BeatRenderRecordSchema(BaseModel):
    """Per-beat render audit record bound by `(chapter_id, beat_id)`."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    beat_id: str = Field(..., pattern=r"^b\d{2,}$")
    primitive: str = Field(..., min_length=1)
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    frame_count: int = Field(..., ge=0)
    breathing_tail_frames: int = Field(default=0, ge=0)
    max_subtitle_lines: Literal[1, 2] = 1
    safe_zone_bottom_px: int = Field(..., ge=0)
    check_frames: List[int] = Field(default_factory=list)
    layout_checks: List[FrameLayoutCheckSchema] = Field(default_factory=list)
    repair_attempts: int = Field(default=0, ge=0)
    scene_html_path: Optional[str] = None
    illustrative_badge_rendered: bool = False
    media_asset_id: Optional[str] = None

    @model_validator(mode="after")
    def _check_frames_consistency(self) -> "BeatRenderRecordSchema":
        if self.end_frame < self.start_frame:
            raise ValueError(f"Beat {self.beat_id}: end_frame < start_frame")
        if self.frame_count != self.end_frame - self.start_frame:
            raise ValueError(f"Beat {self.beat_id}: frame_count != end_frame - start_frame")
        if self.breathing_tail_frames > self.frame_count:
            raise ValueError(f"Beat {self.beat_id}: breathing_tail_frames > frame_count")
        return self


class ChapterRenderArtifactSchema(BaseModel):
    """Per-chapter rendered video artifact record."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    visual_hash: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    backend: str = Field(..., min_length=1)
    fps: int = Field(..., ge=24, le=60)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    frame_count: int = Field(..., ge=1)
    duration_ms: int = Field(..., gt=0)
    video_path: str = Field(..., min_length=1)
    video_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    beats: List[BeatRenderRecordSchema] = Field(..., min_length=1)
    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_chapter_frame_sum(self) -> "ChapterRenderArtifactSchema":
        if sum(b.frame_count for b in self.beats) != self.frame_count:
            raise ValueError(
                f"Chapter {self.chapter_id}: sum(beat.frame_count) != chapter frame_count"
            )
        return self


class RenderManifestArtifact(BaseModel):
    """Root schema for `06_render_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    render_stack: Literal["playwright-cdp", "stub_dev"] = "playwright-cdp"
    fps: int = Field(default=30, ge=24, le=60)
    scale: float = Field(default=1.0, gt=0.0, le=2.0, allow_inf_nan=False)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    prod_mode: bool = False
    ai_label_enabled: bool = True
    ai_badge_text: str = Field(default="AI 辅助生成", min_length=1, max_length=20)
    ai_badge_box_px: Dict[str, int] = Field(default_factory=dict)
    subtitle_style_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    chapters: List[ChapterRenderArtifactSchema] = Field(..., min_length=1)
    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_chapters_and_prod(self) -> "RenderManifestArtifact":
        seen: set[str] = set()
        for ch in self.chapters:
            if ch.chapter_id in seen:
                raise ValueError(f"Duplicate chapter_id {ch.chapter_id} in RenderManifestArtifact")
            seen.add(ch.chapter_id)
            if ch.fps != self.fps:
                raise ValueError(f"Chapter {ch.chapter_id} fps ({ch.fps}) != manifest fps ({self.fps})")
            if ch.width != self.width or ch.height != self.height:
                raise ValueError(f"Chapter {ch.chapter_id} dimensions != manifest dimensions")
        if self.prod_mode and not self.ai_label_enabled:
            raise ValueError("ai_label_enabled must be True when prod_mode=True")
        if self.prod_mode and self.render_stack == "stub_dev":
            raise ValueError("stub_dev render_stack is forbidden when prod_mode=True")
        return self
