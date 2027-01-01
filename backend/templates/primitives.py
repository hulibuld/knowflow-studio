"""5+1 deterministic HTML/SVG cognitive primitives with `check_frames` & safe-zone contracts."""

from __future__ import annotations

import html
import math
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from backend.schemas.storyboard import (
    DataChartPayload,
    EditorialCardPayload,
    EvidenceDocPayload,
    MediaStagePayload,
    PrimitivePayload,
    PrimitiveType,
    SplitComparePayload,
    TimelineCyclePayload,
)
from backend.templates.themes import RenderTheme, resolve_theme


def _esc(text: Optional[str]) -> str:
    return html.escape(str(text or ""), quote=True)


def _clamp_check_frames(raw_frames: Sequence[int], beat_dur_frames: int) -> List[int]:
    """Return sorted unique frame indices strictly within `[0, max(0, beat_dur_frames - 1)]`."""
    if beat_dur_frames <= 0:
        return []
    last = beat_dur_frames - 1
    out = sorted({max(0, min(last, int(f))) for f in raw_frames})
    return out


def check_frames_editorial_card(beat_dur_frames: int) -> List[int]:
    if beat_dur_frames <= 0:
        return []
    return _clamp_check_frames(
        [0, round(beat_dur_frames * 0.25), round(beat_dur_frames * 0.65), beat_dur_frames - 1],
        beat_dur_frames,
    )


def check_frames_timeline_cycle(beat_dur_frames: int) -> List[int]:
    if beat_dur_frames <= 0:
        return []
    return _clamp_check_frames(
        [
            0,
            round(beat_dur_frames * 0.20),
            round(beat_dur_frames * 0.50),
            round(beat_dur_frames * 0.80),
            beat_dur_frames - 1,
        ],
        beat_dur_frames,
    )


def check_frames_split_compare(beat_dur_frames: int) -> List[int]:
    if beat_dur_frames <= 0:
        return []
    return _clamp_check_frames(
        [0, round(beat_dur_frames * 0.30), round(beat_dur_frames * 0.70), beat_dur_frames - 1],
        beat_dur_frames,
    )


def check_frames_data_chart(beat_dur_frames: int) -> List[int]:
    if beat_dur_frames <= 0:
        return []
    return _clamp_check_frames(
        [
            0,
            round(beat_dur_frames * 0.25),
            round(beat_dur_frames * 0.55),
            round(beat_dur_frames * 0.85),
            beat_dur_frames - 1,
        ],
        beat_dur_frames,
    )


def check_frames_evidence_doc(beat_dur_frames: int) -> List[int]:
    if beat_dur_frames <= 0:
        return []
    return _clamp_check_frames(
        [0, round(beat_dur_frames * 0.35), beat_dur_frames - 1],
        beat_dur_frames,
    )


def check_frames_media_stage(beat_dur_frames: int) -> List[int]:
    if beat_dur_frames <= 0:
        return []
    return _clamp_check_frames(
        [0, round(beat_dur_frames * 0.50), beat_dur_frames - 1],
        beat_dur_frames,
    )


@dataclass(frozen=True)
class PrimitiveSpec:
    primitive: PrimitiveType
    check_frames: Callable[[int], List[int]]
    max_title_chars: int
    max_items: int


PRIMITIVE_SPECS: Dict[PrimitiveType, PrimitiveSpec] = {
    PrimitiveType.EDITORIAL_CARD: PrimitiveSpec(
        primitive=PrimitiveType.EDITORIAL_CARD,
        check_frames=check_frames_editorial_card,
        max_title_chars=14,
        max_items=3,
    ),
    PrimitiveType.TIMELINE_CYCLE: PrimitiveSpec(
        primitive=PrimitiveType.TIMELINE_CYCLE,
        check_frames=check_frames_timeline_cycle,
        max_title_chars=16,
        max_items=5,
    ),
    PrimitiveType.SPLIT_COMPARE: PrimitiveSpec(
        primitive=PrimitiveType.SPLIT_COMPARE,
        check_frames=check_frames_split_compare,
        max_title_chars=16,
        max_items=6,
    ),
    PrimitiveType.DATA_CHART: PrimitiveSpec(
        primitive=PrimitiveType.DATA_CHART,
        check_frames=check_frames_data_chart,
        max_title_chars=18,
        max_items=8,
    ),
    PrimitiveType.EVIDENCE_DOC: PrimitiveSpec(
        primitive=PrimitiveType.EVIDENCE_DOC,
        check_frames=check_frames_evidence_doc,
        max_title_chars=28,
        max_items=1,
    ),
    PrimitiveType.MEDIA_STAGE: PrimitiveSpec(
        primitive=PrimitiveType.MEDIA_STAGE,
        check_frames=check_frames_media_stage,
        max_title_chars=28,
        max_items=1,
    ),
}


def get_primitive_check_frames(primitive: PrimitiveType, beat_dur_frames: int) -> List[int]:
    spec = PRIMITIVE_SPECS[primitive]
    return spec.check_frames(beat_dur_frames)


def _render_editorial_card_body(payload: EditorialCardPayload, theme: RenderTheme) -> str:
    subtitle_html = (
        f'<div class="kf-subtitle">{_esc(payload.subtitle)}</div>' if payload.subtitle else ""
    )
    items_html = []
    for idx, bullet in enumerate(payload.bullets):
        items_html.append(
            f'<div class="kf-bullet kf-anim-item" data-stagger="{idx}">'
            f'<span class="kf-bullet-num">0{idx + 1}</span>'
            f'<span class="kf-bullet-text">{_esc(bullet)}</span>'
            f"</div>"
        )
    return (
        '<section class="kf-card kf-editorial" data-kf-content="1">'
        '<div class="kf-accent-bar"></div>'
        f'<h1 class="kf-title">{_esc(payload.title)}</h1>'
        f"{subtitle_html}"
        f'<div class="kf-bullet-list">{"".join(items_html)}</div>'
        "</section>"
    )


def _render_timeline_cycle_body(payload: TimelineCyclePayload, theme: RenderTheme) -> str:
    nodes_html = []
    n = len(payload.nodes)
    for idx, node in enumerate(payload.nodes):
        detail_html = f'<div class="kf-node-detail">{_esc(node.detail)}</div>' if node.detail else ""
        nodes_html.append(
            f'<div class="kf-tl-node kf-anim-item" data-stagger="{idx}" data-node-index="{idx}">'
            f'<div class="kf-tl-dot">{idx + 1}</div>'
            f'<div class="kf-tl-label">{_esc(node.label)}</div>'
            f'<div class="kf-tl-title">{_esc(node.title)}</div>'
            f"{detail_html}"
            f"</div>"
        )
    return (
        f'<section class="kf-card kf-timeline" data-kf-content="1" data-node-count="{n}">'
        f'<h1 class="kf-title">{_esc(payload.title)}</h1>'
        '<div class="kf-tl-track"><div class="kf-tl-progress" id="kf-tl-progress"></div></div>'
        f'<div class="kf-tl-grid" style="grid-template-columns: repeat({n}, minmax(0, 1fr));">'
        f'{"".join(nodes_html)}</div>'
        "</section>"
    )


def _render_split_compare_body(payload: SplitComparePayload, theme: RenderTheme) -> str:
    left_li = "".join(
        f'<li class="kf-cmp-item kf-anim-item" data-stagger="{i}">{_esc(item)}</li>'
        for i, item in enumerate(payload.left_items)
    )
    right_li = "".join(
        f'<li class="kf-cmp-item kf-anim-item" data-stagger="{i + len(payload.left_items)}">{_esc(item)}</li>'
        for i, item in enumerate(payload.right_items)
    )
    return (
        '<section class="kf-card kf-split" data-kf-content="1">'
        f'<h1 class="kf-title">{_esc(payload.title)}</h1>'
        '<div class="kf-split-cols">'
        '<div class="kf-split-col kf-split-left">'
        f'<div class="kf-col-head">{_esc(payload.left_heading)}</div>'
        f'<ul class="kf-cmp-list">{left_li}</ul>'
        "</div>"
        '<div class="kf-split-col kf-split-right">'
        f'<div class="kf-col-head">{_esc(payload.right_heading)}</div>'
        f'<ul class="kf-cmp-list">{right_li}</ul>'
        "</div>"
        "</div>"
        "</section>"
    )


def _render_data_chart_body(payload: DataChartPayload, theme: RenderTheme) -> str:
    pts = payload.points
    vals: List[float] = []
    for p in pts:
        if isinstance(p.value, bool):
            raise ValueError(f"data_chart point value must be finite number, not bool: {p.value!r}")
        v = float(p.value)
        if not math.isfinite(v):
            raise ValueError(f"data_chart point value must be finite, got {p.value!r}")
        vals.append(v)
    v_min = min(0.0, min(vals))
    v_max = max(vals)
    span = v_max - v_min
    if not math.isfinite(span) or span <= 1e-9:
        span = max(abs(v_max), 1.0)

    svg_w = 1280
    svg_h = 460
    pad_l, pad_r, pad_t, pad_b = 70, 40, 48, 86
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b
    n = len(pts)

    def _y_of(v: float) -> float:
        norm = (v - v_min) / span
        return pad_t + plot_h * (1.0 - max(0.0, min(1.0, norm)))

    y_zero = _y_of(0.0)
    elements: List[str] = [
        f'<line x1="{pad_l}" y1="{y_zero:.1f}" x2="{svg_w - pad_r}" y2="{y_zero:.1f}" '
        f'stroke="{_esc(theme.border_color)}" stroke-width="2" />'
    ]

    if payload.chart_type == "bar":
        slot_w = plot_w / max(1, n)
        bar_w = min(110.0, slot_w * 0.56)
        for i, pt in enumerate(pts):
            cx = pad_l + slot_w * (i + 0.5)
            bx = cx - bar_w / 2.0
            vy = _y_of(float(pt.value))
            top = min(vy, y_zero)
            bh = max(4.0, abs(y_zero - vy))
            color = theme.chart_palette[i % len(theme.chart_palette)]
            val_str = f"{pt.value:g}"
            elements.append(
                f'<rect class="kf-chart-bar" data-target-y="{top:.1f}" data-target-h="{bh:.1f}" '
                f'data-zero-y="{y_zero:.1f}" x="{bx:.1f}" y="{top:.1f}" width="{bar_w:.1f}" '
                f'height="{bh:.1f}" rx="8" fill="{_esc(color)}" />'
            )
            elements.append(
                f'<text x="{cx:.1f}" y="{max(26.0, top - 12.0):.1f}" text-anchor="middle" '
                f'fill="{_esc(theme.text_primary)}" font-size="24" font-weight="700">{_esc(val_str)}</text>'
            )
            elements.append(
                f'<text x="{cx:.1f}" y="{svg_h - 32}" text-anchor="middle" '
                f'fill="{_esc(theme.text_secondary)}" font-size="22">{_esc(pt.label)}</text>'
            )
    else:
        step_x = plot_w / max(1, n - 1) if n > 1 else 0.0
        coords: List[tuple[float, float]] = []
        for i, pt in enumerate(pts):
            cx = pad_l + step_x * i
            cy = _y_of(float(pt.value))
            coords.append((cx, cy))
        points_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        stroke_color = theme.chart_palette[0]
        if payload.chart_type == "area" and coords:
            area_pts = (
                f"{coords[0][0]:.1f},{y_zero:.1f} "
                + points_attr
                + f" {coords[-1][0]:.1f},{y_zero:.1f}"
            )
            elements.append(
                f'<polygon class="kf-chart-area" points="{area_pts}" '
                f'fill="{_esc(stroke_color)}" fill-opacity="0.18" />'
            )
        elements.append(
            f'<polyline class="kf-chart-line" points="{points_attr}" fill="none" '
            f'stroke="{_esc(stroke_color)}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" />'
        )
        for i, ((cx, cy), pt) in enumerate(zip(coords, pts)):
            val_str = f"{pt.value:g}"
            elements.append(
                f'<circle class="kf-chart-dot" data-stagger="{i}" cx="{cx:.1f}" cy="{cy:.1f}" r="9" '
                f'fill="{_esc(stroke_color)}" stroke="{_esc(theme.bg_surface)}" stroke-width="3" />'
            )
            elements.append(
                f'<text x="{cx:.1f}" y="{max(26.0, cy - 18.0):.1f}" text-anchor="middle" '
                f'fill="{_esc(theme.text_primary)}" font-size="22" font-weight="700">{_esc(val_str)}</text>'
            )
            elements.append(
                f'<text x="{cx:.1f}" y="{svg_h - 32}" text-anchor="middle" '
                f'fill="{_esc(theme.text_secondary)}" font-size="22">{_esc(pt.label)}</text>'
            )

    illustrative_html = (
        '<span class="kf-illustrative-badge" data-illustrative-badge="1">示意图</span>'
        if payload.is_illustrative
        else ""
    )
    unit_html = (
        f'<span class="kf-unit-label">单位：{_esc(payload.unit_label)}</span>'
        if payload.unit_label
        else ""
    )
    return (
        '<section class="kf-card kf-chart" data-kf-content="1">'
        '<div class="kf-chart-header">'
        f'<h1 class="kf-title">{_esc(payload.title)}</h1>'
        f'<div class="kf-chart-meta">{unit_html}{illustrative_html}</div>'
        "</div>"
        f'<svg class="kf-chart-svg" viewBox="0 0 {svg_w} {svg_h}" role="img" aria-label="{_esc(payload.title)}">'
        f'{"".join(elements)}'
        "</svg>"
        "</section>"
    )


def _render_evidence_doc_body(payload: EvidenceDocPayload, theme: RenderTheme) -> str:
    note_html = (
        f'<div class="kf-cite-note">{_esc(payload.citation_note)}</div>'
        if payload.citation_note
        else ""
    )
    quote_lines = "<br/>".join(_esc(ln) for ln in payload.quote_body.splitlines())
    return (
        '<section class="kf-card kf-evidence" data-kf-content="1">'
        f'<div class="kf-doc-source">{_esc(payload.source_title)}</div>'
        f'<blockquote class="kf-doc-quote kf-anim-item" data-stagger="0">{quote_lines}</blockquote>'
        f"{note_html}"
        "</section>"
    )


def _render_media_stage_body(
    payload: MediaStagePayload,
    theme: RenderTheme,
    *,
    asset_data_uri: Optional[str] = None,
) -> str:
    caption_html = f'<div class="kf-media-caption">{_esc(payload.caption)}</div>' if payload.caption else ""
    if asset_data_uri:
        media_html = (
            f'<img class="kf-media-img" src="{_esc(asset_data_uri)}" '
            f'style="object-fit: {_esc(payload.fit)};" alt="{_esc(payload.caption or payload.asset_id)}" />'
        )
    else:
        media_html = (
            f'<div class="kf-media-placeholder" data-asset-id="{_esc(payload.asset_id)}">'
            f"{_esc(payload.asset_id)}</div>"
        )
    return (
        '<section class="kf-card kf-media" data-kf-content="1">'
        f'<div class="kf-media-frame">{media_html}</div>'
        f"{caption_html}"
        "</section>"
    )



_OFFLINE_FONT_FILES = (
    ("NotoSansCJKsc-Regular.otf", 400, "opentype"),
    ("NotoSansCJKsc-Bold.otf", 700, "opentype"),
)


def _sanitize_font_family(font_family: str) -> str:
    return _esc(re.sub(r'[\r\n\x00"\\\'{};()<>]', "", str(font_family or "")).strip() or "Noto Sans SC")


def build_offline_font_face_css(
    font_family: str = "Noto Sans CJK SC",
    fonts_dir: Optional[Path | str] = None,
) -> str:
    """Build `@font-face` CSS rules pointing to local cached Noto Sans CJK SC OTF files if present."""
    if fonts_dir is None:
        return ""
    fdir = Path(str(fonts_dir)).expanduser()
    if not fdir.is_dir():
        return ""
    safe_font = _sanitize_font_family(font_family)
    rules: List[str] = []
    for filename, weight, fmt in _OFFLINE_FONT_FILES:
        fp = fdir / filename
        if fp.is_file():
            uri = fp.resolve().as_uri()
            rules.append(
                f'  @font-face {{ font-family: "{safe_font}"; '
                f'src: url("{uri}") format("{fmt}"); '
                f"font-weight: {weight}; font-style: normal; font-display: block; }}"
            )
    return "\n".join(rules)


def render_beat_scene_html(
    payload: PrimitivePayload,
    *,
    theme_id: str = "editorial_light",
    font_family: str = "Noto Sans CJK SC",
    canvas_width: int = 1920,
    canvas_height: int = 1080,
    safe_zone_bottom_px: int = 216,
    ai_label_enabled: bool = True,
    ai_badge_text: str = "AI 辅助生成",
    ai_badge_box_px: Optional[Dict[str, int]] = None,
    frame_count: int = 90,
    fps: int = 30,
    breathing_tail_frames: int = 0,
    asset_data_uri: Optional[str] = None,
    fonts_dir: Optional[Path | str] = None,
) -> str:
    """Render a self-contained deterministic HTML5/SVG scene for a single Beat.

    Pure frame-driven animation: `window.__knowflowSetFrame(frameIdx, totalFrames, fps)`
    deterministically sets every animated element state with zero wall-clock timers.
    """
    if isinstance(breathing_tail_frames, bool) or int(breathing_tail_frames) < 0:
        raise ValueError(f"breathing_tail_frames must be a non-negative int, got {breathing_tail_frames!r}")
    tail_frames = int(breathing_tail_frames)
    theme = resolve_theme(theme_id)
    scale = canvas_width / 1920.0
    pad_top = max(24, int(round(92 * scale)))
    pad_side = max(32, int(round(120 * scale)))
    pad_bottom = max(24, int(round(safe_zone_bottom_px + 24 * scale)))

    if isinstance(payload, EditorialCardPayload):
        body_html = _render_editorial_card_body(payload, theme)
    elif isinstance(payload, TimelineCyclePayload):
        body_html = _render_timeline_cycle_body(payload, theme)
    elif isinstance(payload, SplitComparePayload):
        body_html = _render_split_compare_body(payload, theme)
    elif isinstance(payload, DataChartPayload):
        body_html = _render_data_chart_body(payload, theme)
    elif isinstance(payload, EvidenceDocPayload):
        body_html = _render_evidence_doc_body(payload, theme)
    elif isinstance(payload, MediaStagePayload):
        body_html = _render_media_stage_body(payload, theme, asset_data_uri=asset_data_uri)
    else:
        raise ValueError(f"Unsupported primitive payload: {type(payload).__name__}")

    badge_html = ""
    if ai_label_enabled and ai_badge_box_px:
        bx = int(ai_badge_box_px["x"])
        by = int(ai_badge_box_px["y"])
        bw = int(ai_badge_box_px["width"])
        bh = int(ai_badge_box_px["height"])
        badge_font = max(12, int(round(20 * scale)))
        badge_html = (
            f'<div class="kf-ai-badge" id="kf-ai-badge" data-ai-badge="1" '
            f'style="left:{bx}px;top:{by}px;width:{bw}px;height:{bh}px;font-size:{badge_font}px;">'
            f"{_esc(ai_badge_text)}</div>"
        )

    title_px = max(20, int(round(56 * scale)))
    subtitle_px = max(14, int(round(30 * scale)))
    body_px = max(14, int(round(32 * scale)))
    small_px = max(12, int(round(22 * scale)))
    card_pad = max(18, int(round(48 * scale)))
    radius = max(10, int(round(24 * scale)))
    safe_font = _sanitize_font_family(font_family)
    font_face_css = build_offline_font_face_css(font_family, fonts_dir=fonts_dir)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width={canvas_width}, height={canvas_height}, initial-scale=1.0" />
<title>KnowFlow Scene</title>
<style>
{font_face_css}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {canvas_width}px;
    height: {canvas_height}px;
    overflow: hidden;
    background: {theme.bg_primary};
    color: {theme.text_primary};
    font-family: "{safe_font}", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .kf-stage {{
    position: relative;
    width: {canvas_width}px;
    height: {canvas_height}px;
    padding: {pad_top}px {pad_side}px {pad_bottom}px {pad_side}px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .kf-card {{
    width: 100%;
    max-height: 100%;
    background: {theme.bg_surface};
    border: 2px solid {theme.border_color};
    border-radius: {radius}px;
    padding: {card_pad}px;
    display: flex;
    flex-direction: column;
    gap: {max(12, int(round(24 * scale)))}px;
    overflow: hidden;
  }}
  .kf-accent-bar {{
    width: {max(36, int(round(84 * scale)))}px;
    height: {max(4, int(round(8 * scale)))}px;
    border-radius: 4px;
    background: {theme.accent_primary};
  }}
  .kf-title {{
    font-size: {title_px}px;
    line-height: 1.25;
    font-weight: 700;
    color: {theme.text_primary};
  }}
  .kf-subtitle {{
    font-size: {subtitle_px}px;
    line-height: 1.35;
    color: {theme.text_secondary};
  }}
  .kf-bullet-list {{ display: flex; flex-direction: column; gap: {max(10, int(round(18 * scale)))}px; }}
  .kf-bullet {{
    display: flex;
    align-items: baseline;
    gap: {max(10, int(round(18 * scale)))}px;
    padding: {max(8, int(round(16 * scale)))}px {max(12, int(round(22 * scale)))}px;
    background: {theme.bg_subtle};
    border-radius: {max(8, int(round(14 * scale)))}px;
    font-size: {body_px}px;
    line-height: 1.4;
  }}
  .kf-bullet-num {{ font-weight: 700; color: {theme.accent_primary}; flex-shrink: 0; }}
  .kf-tl-track {{
    width: 100%;
    height: {max(4, int(round(8 * scale)))}px;
    background: {theme.bg_subtle};
    border-radius: 999px;
    overflow: hidden;
  }}
  .kf-tl-progress {{
    width: 100%;
    height: 100%;
    background: {theme.accent_primary};
    transform-origin: left center;
  }}
  .kf-tl-grid {{ display: grid; gap: {max(10, int(round(20 * scale)))}px; }}
  .kf-tl-node {{
    background: {theme.bg_subtle};
    border-radius: {max(8, int(round(16 * scale)))}px;
    padding: {max(10, int(round(20 * scale)))}px;
    display: flex;
    flex-direction: column;
    gap: {max(6, int(round(10 * scale)))}px;
  }}
  .kf-tl-dot {{
    width: {max(22, int(round(40 * scale)))}px;
    height: {max(22, int(round(40 * scale)))}px;
    border-radius: 50%;
    background: {theme.accent_primary};
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: {small_px}px;
    font-weight: 700;
  }}
  .kf-tl-label {{ font-size: {small_px}px; font-weight: 700; color: {theme.accent_secondary}; }}
  .kf-tl-title {{ font-size: {max(14, int(round(28 * scale)))}px; font-weight: 700; }}
  .kf-node-detail {{ font-size: {small_px}px; color: {theme.text_secondary}; line-height: 1.35; }}
  .kf-split-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: {max(14, int(round(28 * scale)))}px; }}
  .kf-split-col {{
    background: {theme.bg_subtle};
    border-radius: {max(8, int(round(16 * scale)))}px;
    padding: {max(12, int(round(26 * scale)))}px;
  }}
  .kf-col-head {{
    font-size: {subtitle_px}px;
    font-weight: 700;
    color: {theme.accent_primary};
    margin-bottom: {max(8, int(round(16 * scale)))}px;
  }}
  .kf-split-right .kf-col-head {{ color: {theme.accent_secondary}; }}
  .kf-cmp-list {{ list-style: none; display: flex; flex-direction: column; gap: {max(8, int(round(14 * scale)))}px; }}
  .kf-cmp-item {{ font-size: {max(14, int(round(28 * scale)))}px; line-height: 1.4; }}
  .kf-chart-header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; }}
  .kf-chart-meta {{ display: flex; align-items: center; gap: 12px; }}
  .kf-unit-label {{ font-size: {small_px}px; color: {theme.text_muted}; }}
  .kf-illustrative-badge {{
    padding: 4px 12px;
    border-radius: 999px;
    background: {theme.accent_primary};
    color: #fff;
    font-size: {small_px}px;
    font-weight: 700;
  }}
  .kf-chart-svg {{ width: 100%; height: auto; max-height: {max(200, int(round(500 * scale)))}px; display: block; }}
  .kf-doc-source {{ font-size: {subtitle_px}px; font-weight: 700; color: {theme.accent_primary}; }}
  .kf-doc-quote {{
    border-left: {max(4, int(round(8 * scale)))}px solid {theme.accent_primary};
    padding: {max(10, int(round(20 * scale)))}px {max(14, int(round(28 * scale)))}px;
    background: {theme.bg_subtle};
    border-radius: 0 {max(8, int(round(14 * scale)))}px {max(8, int(round(14 * scale)))}px 0;
    font-size: {max(16, int(round(34 * scale)))}px;
    line-height: 1.55;
    color: {theme.text_primary};
  }}
  .kf-cite-note {{ font-size: {small_px}px; color: {theme.text_muted}; text-align: right; }}
  .kf-media-frame {{
    width: 100%;
    height: {max(220, int(round(520 * scale)))}px;
    background: {theme.bg_subtle};
    border-radius: {max(8, int(round(14 * scale)))}px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .kf-media-img {{ width: 100%; height: 100%; display: block; }}
  .kf-media-placeholder {{ font-size: {subtitle_px}px; color: {theme.text_muted}; }}
  .kf-media-caption {{ font-size: {small_px}px; color: {theme.text_secondary}; text-align: center; }}
  .kf-ai-badge {{
    position: absolute;
    display: flex;
    align-items: center;
    justify-content: center;
    background: {theme.badge_bg};
    color: {theme.badge_text};
    border-radius: 999px;
    font-weight: 700;
    letter-spacing: 0.04em;
    pointer-events: none;
    z-index: 999;
  }}
</style>
</head>
<body data-total-frames="{int(frame_count)}" data-fps="{int(fps)}" data-breathing-tail-frames="{tail_frames}">
  <main class="kf-stage" id="kf-stage">
    {body_html}
    {badge_html}
  </main>
  <script>
    window.__knowflowSetFrame = function(frameIdx, totalFrames, fps) {{
      var total = Math.max(1, Number(totalFrames) || 1);
      var tail = Math.max(0, Math.min(total - 1, {tail_frames}));
      var activeFrames = Math.max(1, total - tail);
      var f = Math.max(0, Math.min(total - 1, Number(frameIdx) || 0));
      var progress = activeFrames > 1 ? Math.min(1.0, f / (activeFrames - 1)) : 1.0;
      var reveal = Math.min(1.0, progress / 0.45);
      var items = document.querySelectorAll(".kf-anim-item");
      for (var i = 0; i < items.length; i++) {{
        var stagger = Number(items[i].getAttribute("data-stagger") || i);
        var localP = Math.max(0.0, Math.min(1.0, (reveal - stagger * 0.08) / 0.4));
        items[i].style.opacity = String(0.15 + 0.85 * localP);
        items[i].style.transform = "translateY(" + ((1.0 - localP) * 18).toFixed(2) + "px)";
      }}
      var tlProg = document.getElementById("kf-tl-progress");
      if (tlProg) {{
        tlProg.style.transform = "scaleX(" + Math.max(0.05, progress).toFixed(4) + ")";
      }}
      var bars = document.querySelectorAll(".kf-chart-bar");
      for (var b = 0; b < bars.length; b++) {{
        var ty = Number(bars[b].getAttribute("data-target-y"));
        var th = Number(bars[b].getAttribute("data-target-h"));
        var zy = Number(bars[b].getAttribute("data-zero-y"));
        var curH = Math.max(2.0, th * Math.max(0.05, reveal));
        var curY = ty < zy ? (zy - curH) : zy;
        bars[b].setAttribute("y", curY.toFixed(1));
        bars[b].setAttribute("height", curH.toFixed(1));
      }}
      document.body.setAttribute("data-current-frame", String(f));
      return {{ frame: f, progress: progress }};
    }};
    window.__knowflowSetFrame(0, {int(frame_count)}, {int(fps)});
  </script>
</body>
</html>
"""
