"""Shared `subtitle_style.json` contract between Stage 6 render kernel and FFmpeg `libass`."""

from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path
from typing import Dict, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_SUBTITLE_STYLE_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "subtitle_style.json"
)


class AIBadgeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled_by_default: bool = True
    position: Literal["top_right", "top_left", "bottom_right"] = "top_right"
    text: str = Field(default="AI 辅助生成", min_length=1, max_length=20)
    margin_top_px: int = Field(default=28, ge=0)
    margin_right_px: int = Field(default=36, ge=0)
    width_px: int = Field(default=176, gt=0)
    height_px: int = Field(default=40, gt=0)


class SubtitleStyleConfig(BaseModel):
    """Single source of truth for subtitle rendering, `libass`, and safe-zone collision boxes."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    canvas_width: int = Field(default=1920, gt=0)
    canvas_height: int = Field(default=1080, gt=0)
    font_family: str = Field(default="Noto Sans CJK SC", min_length=1)
    font_weight: Literal["Regular", "Bold"] = "Bold"
    fontsdir: str = Field(default="~/.cache/knowflow/fonts", min_length=1)
    font_size_px: int = Field(default=48, ge=16, le=120)
    line_height_ratio: float = Field(default=1.32, ge=1.0, le=2.0, allow_inf_nan=False)
    margin_bottom_px: int = Field(default=56, ge=0)
    margin_horizontal_px: int = Field(default=140, ge=0)
    max_chars_per_line: int = Field(default=16, ge=8, le=32)
    max_lines: Literal[1, 2] = 2
    primary_color_ass: str = Field(default="&H00FFFFFF", pattern=r"^&H[0-9A-Fa-f]{8}$")
    outline_color_ass: str = Field(default="&H00141414", pattern=r"^&H[0-9A-Fa-f]{8}$")
    back_color_ass: str = Field(default="&H80000000", pattern=r"^&H[0-9A-Fa-f]{8}$")
    outline_px: float = Field(default=3.0, ge=0.0, allow_inf_nan=False)
    shadow_px: float = Field(default=1.5, ge=0.0, allow_inf_nan=False)
    safe_zone_padding_top_px: int = Field(default=24, ge=0)
    ai_badge: AIBadgeConfig = Field(default_factory=AIBadgeConfig)

    @model_validator(mode="after")
    def _check_badge_bounds(self) -> "SubtitleStyleConfig":
        box = self.ai_badge_box_px()
        if (
            box["x"] < 0
            or box["y"] < 0
            or box["x"] + box["width"] > self.canvas_width
            or box["y"] + box["height"] > self.canvas_height
        ):
            raise ValueError(
                f"ai_badge box {box} exceeds canvas bounds {self.canvas_width}x{self.canvas_height}"
            )
        if self.margin_horizontal_px * 2 >= self.canvas_width:
            raise ValueError(
                f"margin_horizontal_px * 2 ({self.margin_horizontal_px * 2}) >= canvas_width ({self.canvas_width})"
            )
        safe_h = self.bottom_safe_zone_height_px(self.max_lines)
        if safe_h >= self.canvas_height:
            raise ValueError(
                f"bottom_safe_zone_height_px ({safe_h}) >= canvas_height ({self.canvas_height})"
            )
        return self

    def resolved_fontsdir(self) -> Path:
        return Path(self.fontsdir).expanduser()

    def bottom_safe_zone_height_px(self, max_subtitle_lines: Literal[1, 2]) -> int:
        """Compute reserved bottom safe-zone height in px for 1 or 2 subtitle lines."""
        lines = max(1, min(self.max_lines, int(max_subtitle_lines)))
        text_block_h = math.ceil(lines * self.font_size_px * self.line_height_ratio)
        outline_pad = math.ceil((self.outline_px + self.shadow_px) * 2)
        return self.margin_bottom_px + text_block_h + outline_pad + self.safe_zone_padding_top_px

    def ai_badge_box_px(self) -> Dict[str, int]:
        """Compute [x, y, width, height] collision box for the visible AI disclosure badge."""
        b = self.ai_badge
        if b.position == "top_left":
            x, y = b.margin_right_px, b.margin_top_px
        elif b.position == "bottom_right":
            x = self.canvas_width - b.margin_right_px - b.width_px
            y = self.canvas_height - b.margin_top_px - b.height_px
        else:
            x = self.canvas_width - b.margin_right_px - b.width_px
            y = b.margin_top_px
        return {"x": x, "y": y, "width": b.width_px, "height": b.height_px}


def _read_default_subtitle_style_text() -> str:
    try:
        return resources.files("backend.assets").joinpath("subtitle_style.json").read_text(encoding="utf-8")
    except Exception:
        return DEFAULT_SUBTITLE_STYLE_PATH.read_text(encoding="utf-8")


def load_subtitle_style(path: Path | str | None = None) -> SubtitleStyleConfig:
    """Load and validate packaged `subtitle_style.json` (or explicit custom path)."""
    if path is not None:
        raw = Path(path).read_text(encoding="utf-8")
    else:
        raw = _read_default_subtitle_style_text()
    data = json.loads(raw)
    return SubtitleStyleConfig.model_validate(data)
