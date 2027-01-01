"""Layout safe-zone geometry, collision math, and DOM measurement script for Stage 6a."""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from backend.schemas.render import FrameLayoutCheckSchema, LayoutBoxSchema
from backend.schemas.subtitle_style import SubtitleStyleConfig

OVERFLOW_TOLERANCE_PX = 1.5

# Evaluated inside Playwright page after `await document.fonts.ready` and `__knowflowSetFrame(...)`
DOM_LAYOUT_PROBE_JS = r"""
() => {
  const docEl = document.documentElement;
  const body = document.body;
  const contentEls = Array.from(document.querySelectorAll('[data-kf-content="1"]'));
  const contentBoxes = [];
  let maxOverflowX = Math.max(0, docEl.scrollWidth - docEl.clientWidth, body.scrollWidth - body.clientWidth);
  let maxOverflowY = Math.max(0, docEl.scrollHeight - docEl.clientHeight, body.scrollHeight - body.clientHeight);
  for (const el of contentEls) {
    const r = el.getBoundingClientRect();
    contentBoxes.push({ x: r.left, y: r.top, width: r.width, height: r.height });
    maxOverflowX = Math.max(maxOverflowX, el.scrollWidth - el.clientWidth);
    maxOverflowY = Math.max(maxOverflowY, el.scrollHeight - el.clientHeight);
  }
  const badgeEl = document.getElementById('kf-ai-badge');
  let badgeBox = null;
  if (badgeEl) {
    const br = badgeEl.getBoundingClientRect();
    badgeBox = { x: br.left, y: br.top, width: br.width, height: br.height };
  }
  const fontsReady = !document.fonts || document.fonts.status === 'loaded';
  const textContent = (body && body.innerText) ? body.innerText : '';
  const missingGlyphs = textContent.includes('\uFFFD') || textContent.includes('\u25A1');
  return {
    overflow_x_px: Number(maxOverflowX) || 0,
    overflow_y_px: Number(maxOverflowY) || 0,
    content_boxes: contentBoxes,
    badge_box: badgeBox,
    fonts_ready: Boolean(fontsReady),
    missing_glyphs: Boolean(missingGlyphs),
  };
}
"""


def compute_scaled_canvas(style: SubtitleStyleConfig, scale: float) -> Tuple[int, int]:
    """Compute even-dimension canvas `(width, height)` for `yuv420p` compatibility."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    sf = float(scale)
    if not math.isfinite(sf) or sf <= 0.0 or sf > 2.0:
        raise ValueError(f"scale must be in (0.0, 2.0], got {scale!r}")
    w = max(2, int(round(style.canvas_width * sf)))
    h = max(2, int(round(style.canvas_height * sf)))
    # Enforce even dimensions required by libx264 yuv420p
    if w % 2 != 0:
        w += 1
    if h % 2 != 0:
        h += 1
    return w, h


def compute_scaled_safe_zone_height_px(
    style: SubtitleStyleConfig,
    max_subtitle_lines: Literal[1, 2],
    scale: float,
) -> int:
    base_h = style.bottom_safe_zone_height_px(max_subtitle_lines)
    return max(1, int(round(base_h * float(scale))))


def compute_safe_zone_box(
    *,
    canvas_width: int,
    canvas_height: int,
    safe_zone_bottom_px: int,
) -> LayoutBoxSchema:
    y = max(0.0, float(canvas_height - safe_zone_bottom_px))
    return LayoutBoxSchema(
        x=0.0,
        y=y,
        width=float(canvas_width),
        height=float(max(0, canvas_height - y)),
    )


def compute_scaled_ai_badge_box(
    style: SubtitleStyleConfig,
    scale: float,
) -> Dict[str, int]:
    raw = style.ai_badge_box_px()
    sf = float(scale)
    return {
        "x": max(0, int(round(raw["x"] * sf))),
        "y": max(0, int(round(raw["y"] * sf))),
        "width": max(1, int(round(raw["width"] * sf))),
        "height": max(1, int(round(raw["height"] * sf))),
    }


def boxes_intersect(a: LayoutBoxSchema, b: LayoutBoxSchema, *, tol: float = 0.5) -> bool:
    """Return True if two axis-aligned boxes strictly overlap beyond `tol` px."""
    if a.width <= 0.0 or a.height <= 0.0 or b.width <= 0.0 or b.height <= 0.0:
        return False
    overlap_x = min(a.right, b.right) - max(a.x, b.x)
    overlap_y = min(a.bottom, b.bottom) - max(a.y, b.y)
    return overlap_x > tol and overlap_y > tol


def evaluate_frame_layout(
    *,
    frame_index: int,
    canvas_width: int,
    canvas_height: int,
    safe_zone_box: LayoutBoxSchema,
    ai_badge_box: Optional[LayoutBoxSchema],
    content_boxes: Sequence[LayoutBoxSchema],
    overflow_x_px: float = 0.0,
    overflow_y_px: float = 0.0,
    fonts_ready: bool = True,
    missing_glyphs: bool = False,
) -> FrameLayoutCheckSchema:
    """Evaluate layout invariants for a single check frame (fail-closed, never shrinks font)."""
    if isinstance(overflow_x_px, bool) or isinstance(overflow_y_px, bool):
        raise ValueError(
            f"overflow values must be finite numbers, not bool: ({overflow_x_px!r}, {overflow_y_px!r})"
        )
    raw_ox = float(overflow_x_px)
    raw_oy = float(overflow_y_px)
    if not math.isfinite(raw_ox) or not math.isfinite(raw_oy):
        raise ValueError(
            f"overflow values must be finite, got ({overflow_x_px!r}, {overflow_y_px!r})"
        )
    reasons: List[str] = []
    ox = max(0.0, raw_ox)
    oy = max(0.0, raw_oy)
    if ox > OVERFLOW_TOLERANCE_PX:
        reasons.append(f"RENDER_LAYOUT_OVERFLOW_X: overflow_x_px={ox:.1f}")
    if oy > OVERFLOW_TOLERANCE_PX:
        reasons.append(f"RENDER_LAYOUT_OVERFLOW_Y: overflow_y_px={oy:.1f}")

    safe_zone_hit = False
    ai_badge_hit = False
    for box in content_boxes:
        if (
            box.x < -OVERFLOW_TOLERANCE_PX
            or box.y < -OVERFLOW_TOLERANCE_PX
            or box.right > canvas_width + OVERFLOW_TOLERANCE_PX
            or box.bottom > canvas_height + OVERFLOW_TOLERANCE_PX
        ):
            reasons.append(
                f"RENDER_CANVAS_BOUNDS_EXCEEDED: box=({box.x:.1f},{box.y:.1f},{box.right:.1f},{box.bottom:.1f})"
            )
        if boxes_intersect(box, safe_zone_box):
            safe_zone_hit = True
        if ai_badge_box is not None and boxes_intersect(box, ai_badge_box):
            ai_badge_hit = True

    if safe_zone_hit:
        reasons.append("RENDER_SAFE_ZONE_COLLISION: content overlaps SmartSub bottom safe zone")
    if ai_badge_hit:
        reasons.append("RENDER_AI_BADGE_COLLISION: content overlaps visible AI disclosure badge")
    if not fonts_ready:
        reasons.append("RENDER_FONTS_NOT_READY: document.fonts.ready did not complete")
    if missing_glyphs:
        reasons.append("RENDER_MISSING_GLYPHS: tofu/replacement glyph detected")

    return FrameLayoutCheckSchema(
        frame_index=int(frame_index),
        ok=len(reasons) == 0,
        overflow_x_px=round(ox, 2),
        overflow_y_px=round(oy, 2),
        safe_zone_collision=safe_zone_hit,
        ai_badge_collision=ai_badge_hit,
        missing_glyphs=missing_glyphs,
        fonts_ready=fonts_ready,
        reasons=reasons,
    )
