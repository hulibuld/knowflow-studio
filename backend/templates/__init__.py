"""5+1 deterministic HTML/SVG cognitive primitives & editorial themes."""

from .primitives import (
    PRIMITIVE_SPECS,
    PrimitiveSpec,
    get_primitive_check_frames,
    render_beat_scene_html,
)
from .themes import THEMES, RenderTheme, resolve_theme

__all__ = [
    "PRIMITIVE_SPECS",
    "PrimitiveSpec",
    "RenderTheme",
    "THEMES",
    "build_offline_font_face_css",
    "get_primitive_check_frames",
    "render_beat_scene_html",
    "resolve_theme",
]
