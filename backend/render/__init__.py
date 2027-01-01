"""Stage 6a render kernel package."""

from .engine import (
    BeatRenderPlan,
    ChapterRenderBackendResult,
    PlaywrightCdpRenderBackend,
    RenderBackend,
    RenderError,
    RenderLayoutError,
    StubDevRenderBackend,
)
from .layout import (
    DOM_LAYOUT_PROBE_JS,
    OVERFLOW_TOLERANCE_PX,
    boxes_intersect,
    compute_safe_zone_box,
    compute_scaled_ai_badge_box,
    compute_scaled_canvas,
    compute_scaled_safe_zone_height_px,
    evaluate_frame_layout,
)

__all__ = [
    "BeatRenderPlan",
    "ChapterRenderBackendResult",
    "DOM_LAYOUT_PROBE_JS",
    "OVERFLOW_TOLERANCE_PX",
    "PlaywrightCdpRenderBackend",
    "RenderBackend",
    "RenderError",
    "RenderLayoutError",
    "StubDevRenderBackend",
    "boxes_intersect",
    "compute_safe_zone_box",
    "compute_scaled_ai_badge_box",
    "compute_scaled_canvas",
    "compute_scaled_safe_zone_height_px",
    "evaluate_frame_layout",
]
