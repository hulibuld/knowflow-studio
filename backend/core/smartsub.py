"""Stage 5 SmartSub conservative atomic line breaker + ASS/SRT exporters."""

from __future__ import annotations

import re
from typing import Dict, List, Literal, Sequence, Tuple

from backend.core.span_align import AlignedSpan, BeatTimelineSlot
from backend.schemas.subtitle_style import SubtitleStyleConfig
from backend.schemas.timeline import ChapterTimelineSchema, SmartSubCueSchema

# Indivisible subtitle atoms:
# 1) Pure number with optional CJK unit or % (e.g., 2025年, 100元, 3倍, 34.9%, 1/3)
# 2) ASCII alphanumeric words/models with internal punctuation (e.g., GPT-4, Qwen3-ForcedAligner-0.6B)
# 3) Single non-whitespace character (CJK ideograph, punctuation, symbol)
_UNIT_SUFFIX = (
    r"(?:万亿|亿元|万元|千元|百元|km²|m²|cm²|mm²|%|℃|℉|°"
    r"|[年月日时分秒元块万亿千百倍个名次位条项家户卷岁度米克升吨斤瓦伏帧])"
)
_ATOM_RE = re.compile(
    r"(?<![A-Za-z0-9])\d{1,2}:\d{2}(?::\d{2})?(?!\d|[A-Za-z])"
    r"|(?<![A-Za-z0-9])[+-]?\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)+(?:(?:" + _UNIT_SUFFIX + r")|(?!\d|[A-Za-z]))"
    r"|(?<![A-Za-z0-9])[+-]?\d+(?:[./]\d+)*(?:(?:" + _UNIT_SUFFIX + r")|(?!\d|[A-Za-z]))"
    r"|[A-Za-z0-9]+(?:[._/:\-+][A-Za-z0-9]+)*%?"
    r"|\S"
)

_CLOSING_PUNCT = frozenset("，。！？；：、）》」】”’,.!?;:)]}%~…—")
_OPENING_PUNCT = frozenset("（《「【“‘([{")
_CONTROL_WS_RE = re.compile(r"[\r\n\t]+")
_UNSAFE_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r" {2,}")


def _sanitize_subtitle_text(text: str) -> str:
    """Strip unsafe control characters and collapse newlines/tabs into single spaces."""
    s = _CONTROL_WS_RE.sub(" ", text or "")
    s = _UNSAFE_CTRL_RE.sub("", s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    return s.strip()


def tokenize_atomic_units(text: str) -> List[str]:
    """Split display text into conservative indivisible atoms preserving ASCII/model/number units."""
    clean = _sanitize_subtitle_text(text)
    if not clean:
        return []

    raw_atoms: List[str] = []
    pos = 0
    for m in _ATOM_RE.finditer(clean):
        if m.start() > pos and raw_atoms:
            # Preserve single inter-word space before an ASCII/alnum token
            gap = clean[pos : m.start()]
            if " " in gap and ((m.group(0)[0].isascii() and raw_atoms[-1][-1].isascii()) or raw_atoms[-1] in _OPENING_PUNCT):
                raw_atoms.append(" ")
        raw_atoms.append(m.group(0))
        pos = m.end()

    # Bind closing punctuation to preceding atom (avoid orphaned leading punctuation)
    merged: List[str] = []
    for tok in raw_atoms:
        if tok == " ":
            merged.append(tok)
            continue
        if len(tok) == 1 and tok in _CLOSING_PUNCT and merged and merged[-1] != " ":
            merged[-1] = merged[-1] + tok
        else:
            merged.append(tok)

    # Fold all consecutive opening punctuation tokens onto the first following non-space atom
    final_atoms: List[str] = []
    i = 0
    while i < len(merged):
        if len(merged[i]) == 1 and merged[i] in _OPENING_PUNCT:
            j = i
            prefix_parts: List[str] = []
            while j < len(merged) and len(merged[j]) == 1 and merged[j] in _OPENING_PUNCT:
                prefix_parts.append(merged[j])
                j += 1
            prefix = "".join(prefix_parts)
            if j < len(merged) and merged[j] != " ":
                final_atoms.append(prefix + merged[j])
                i = j + 1
            else:
                final_atoms.append(prefix)
                i = j
        else:
            final_atoms.append(merged[i])
            i += 1

    return final_atoms


def wrap_atoms_into_lines(
    atoms: Sequence[str],
    *,
    max_chars_per_line: int,
) -> Tuple[List[str], bool]:
    """Wrap indivisible atoms into lines <= max_chars_per_line without breaking inside an atom."""
    lines: List[str] = []
    current = ""
    atomic_overflow = False

    for atom in atoms:
        if atom == " ":
            if not current:
                continue
            if len(current) + 1 <= max_chars_per_line:
                current += " "
            continue

        if len(atom) > max_chars_per_line:
            atomic_overflow = True
            if current.strip():
                lines.append(current.strip())
                current = ""
            lines.append(atom.strip())
            continue

        candidate = (current + atom).strip() if not current else (current + atom)
        if len(candidate.rstrip()) <= max_chars_per_line:
            current = candidate
        else:
            if current.strip():
                lines.append(current.strip())
            current = atom

    if current.strip():
        lines.append(current.strip())

    return lines, atomic_overflow


def build_chapter_smartsubs(
    *,
    beats: Sequence[BeatTimelineSlot],
    aligned_spans: Sequence[AlignedSpan],
    style: SubtitleStyleConfig,
    chapter_slot_dur_ms: int,
) -> Tuple[List[SmartSubCueSchema], Dict[str, Literal[1, 2]], List[str]]:
    """Generate SmartSub cues for a chapter plus per-beat `max_subtitle_lines` (1 or 2) & warnings."""
    spans_by_beat: Dict[str, List[AlignedSpan]] = {}
    for sp in aligned_spans:
        spans_by_beat.setdefault(sp.beat_id, []).append(sp)

    cues: List[SmartSubCueSchema] = []
    max_lines_by_beat: Dict[str, Literal[1, 2]] = {}
    warnings: List[str] = []
    cue_index = 1
    prev_cue_end_ms = 0

    for beat in beats:
        beat_spans = spans_by_beat.get(beat.beat_id, [])
        raw_display = "".join(sp.display_text for sp in beat_spans)
        atoms = tokenize_atomic_units(raw_display)
        if not atoms:
            max_lines_by_beat[beat.beat_id] = 1
            continue

        wrapped_lines, beat_overflow = wrap_atoms_into_lines(
            atoms,
            max_chars_per_line=style.max_chars_per_line,
        )
        if not wrapped_lines:
            max_lines_by_beat[beat.beat_id] = 1
            continue

        if beat_overflow:
            warnings.append(
                f"SMARTSUB_ATOMIC_OVERFLOW_WARN: beat {beat.beat_id} contains an indivisible atom "
                f"exceeding max_chars_per_line={style.max_chars_per_line}."
            )

        # Group wrapped lines into cue pages of at most `style.max_lines` lines each
        max_l = int(style.max_lines)
        pages: List[List[str]] = [
            wrapped_lines[i : i + max_l] for i in range(0, len(wrapped_lines), max_l)
        ]

        # Anchor beat subtitle window to spoken [min_start_ms, max_end_ms] clamped into beat slot & non-overlapping
        beat_start = max(prev_cue_end_ms, beat.slot_start_ms, beat.min_start_ms)
        beat_end = min(chapter_slot_dur_ms, beat.slot_end_ms, max(beat.max_end_ms, beat.slot_start_ms))
        if beat_end <= beat_start:
            beat_start = max(prev_cue_end_ms, beat.slot_start_ms)
            beat_end = min(chapter_slot_dur_ms, max(beat_start, beat.slot_end_ms))

        total_chars = sum(sum(len(line) for line in page) for page in pages)
        total_dur = max(0, beat_end - beat_start)

        beat_max_lines: Literal[1, 2] = 1
        acc_chars = 0
        for p_idx, page_lines in enumerate(pages):
            page_chars = sum(len(line) for line in page_lines)
            if p_idx == 0:
                c_start = beat_start
            else:
                c_start = max(
                    prev_cue_end_ms,
                    beat_start + (round(total_dur * acc_chars / total_chars) if total_chars > 0 else 0),
                )
            acc_chars += page_chars
            if p_idx == len(pages) - 1:
                c_end = beat_end
            else:
                c_end = beat_start + (round(total_dur * acc_chars / total_chars) if total_chars > 0 else 0)
            c_start = max(prev_cue_end_ms, min(c_start, chapter_slot_dur_ms))
            c_end = max(c_start, min(c_end, chapter_slot_dur_ms))

            page_overflow = any(len(line) > style.max_chars_per_line for line in page_lines)
            cues.append(
                SmartSubCueSchema(
                    cue_index=cue_index,
                    beat_id=beat.beat_id,
                    start_ms=c_start,
                    end_ms=c_end,
                    lines=page_lines,
                    atomic_overflow=page_overflow,
                )
            )
            if len(page_lines) >= 2:
                beat_max_lines = 2
            prev_cue_end_ms = c_end
            cue_index += 1

        max_lines_by_beat[beat.beat_id] = beat_max_lines

    return cues, max_lines_by_beat, warnings


def escape_ass_text(text: str) -> str:
    """Escape subtitle text for libass/ASS Dialogue lines, blocking override tag & newline injection."""
    clean = _sanitize_subtitle_text(text)
    # Neutralize ASS backslash escapes (\N, \n, \h) by inserting WORD JOINER (U+2060) after '\'
    clean = clean.replace("\\", "\\\u2060")
    # Escape ASS override block delimiters so user text cannot inject {\pos...} / {\an8} / {\fs...}
    clean = clean.replace("{", r"\{").replace("}", r"\}")
    return clean


def _sanitize_ass_header_field(value: str) -> str:
    clean = _sanitize_subtitle_text(value)
    return clean.replace(",", " ")


def format_ass_time(ms: int) -> str:
    """Format milliseconds into ASS `H:MM:SS.cc` (centiseconds, carry-safe)."""
    clamped = max(0, int(ms))
    total_cs = (clamped + 5) // 10
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def format_srt_time(ms: int) -> str:
    """Format milliseconds into SRT `HH:MM:SS,mmm`."""
    clamped = max(0, int(ms))
    milli = clamped % 1000
    total_s = clamped // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def _build_ass_header(style: SubtitleStyleConfig, *, title: str = "KnowFlow Studio Subtitles") -> str:
    bold_flag = -1 if style.font_weight == "Bold" else 0
    font_name = _sanitize_ass_header_field(style.font_family)
    safe_title = _sanitize_ass_header_field(title)
    outline_str = f"{style.outline_px:g}"
    shadow_str = f"{style.shadow_px:g}"
    # Alignment=2 (bottom-center), BorderStyle=1 (outline + drop shadow), WrapStyle=2 (no auto-wrap; SmartSub controls breaks)
    return "\n".join(
        [
            "[Script Info]",
            f"Title: {safe_title}",
            "ScriptType: v4.00+",
            f"PlayResX: {style.canvas_width}",
            f"PlayResY: {style.canvas_height}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            (
                f"Style: Default,{font_name},{style.font_size_px},"
                f"{style.primary_color_ass},{style.primary_color_ass},"
                f"{style.outline_color_ass},{style.back_color_ass},"
                f"{bold_flag},0,0,0,100,100,0,0,1,{outline_str},{shadow_str},"
                f"2,{style.margin_horizontal_px},{style.margin_horizontal_px},{style.margin_bottom_px},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )


def build_chapter_ass(
    cues: Sequence[SmartSubCueSchema],
    style: SubtitleStyleConfig,
    *,
    title: str = "KnowFlow Studio Subtitles",
    offset_ms: int = 0,
) -> str:
    """Render SmartSub cues into a valid ASS v4.00+ subtitle file matching `SubtitleStyleConfig`."""
    lines = [_build_ass_header(style, title=title)]
    for cue in cues:
        start_s = format_ass_time(cue.start_ms + offset_ms)
        end_s = format_ass_time(max(cue.start_ms, cue.end_ms) + offset_ms)
        escaped_lines = [escape_ass_text(ln) for ln in cue.lines]
        text_body = r"\N".join(escaped_lines)
        lines.append(f"Dialogue: 0,{start_s},{end_s},Default,,0,0,0,,{text_body}")
    return "\n".join(lines) + "\n"


def build_chapter_srt(
    cues: Sequence[SmartSubCueSchema],
    *,
    offset_ms: int = 0,
    start_index: int = 1,
) -> str:
    """Render SmartSub cues into a standard UTF-8 SRT file."""
    blocks: List[str] = []
    idx = start_index
    for cue in cues:
        start_s = format_srt_time(cue.start_ms + offset_ms)
        end_s = format_srt_time(max(cue.start_ms, cue.end_ms) + offset_ms)
        clean_lines = [_sanitize_subtitle_text(ln) for ln in cue.lines]
        blocks.append(f"{idx}\n{start_s} --> {end_s}\n" + "\n".join(clean_lines))
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def build_full_ass(
    chapters: Sequence[ChapterTimelineSchema],
    style: SubtitleStyleConfig,
    *,
    title: str = "KnowFlow Studio Subtitles",
) -> str:
    """Concatenate all chapters' SmartSub cues into a full-video ASS file offset by `chapter_slot_dur_ms`."""
    lines = [_build_ass_header(style, title=title)]
    offset_ms = 0
    for ch in chapters:
        for cue in ch.subtitles:
            start_s = format_ass_time(cue.start_ms + offset_ms)
            end_s = format_ass_time(max(cue.start_ms, cue.end_ms) + offset_ms)
            escaped_lines = [escape_ass_text(ln) for ln in cue.lines]
            text_body = r"\N".join(escaped_lines)
            lines.append(f"Dialogue: 0,{start_s},{end_s},Default,,0,0,0,,{text_body}")
        offset_ms += ch.chapter_slot_dur_ms
    return "\n".join(lines) + "\n"


def build_full_srt(chapters: Sequence[ChapterTimelineSchema]) -> str:
    """Concatenate all chapters' SmartSub cues into a full-video SRT file offset by `chapter_slot_dur_ms`."""
    blocks: List[str] = []
    offset_ms = 0
    idx = 1
    for ch in chapters:
        for cue in ch.subtitles:
            start_s = format_srt_time(cue.start_ms + offset_ms)
            end_s = format_srt_time(max(cue.start_ms, cue.end_ms) + offset_ms)
            clean_lines = [_sanitize_subtitle_text(ln) for ln in cue.lines]
            blocks.append(f"{idx}\n{start_s} --> {end_s}\n" + "\n".join(clean_lines))
            idx += 1
        offset_ms += ch.chapter_slot_dur_ms
    return "\n\n".join(blocks) + ("\n" if blocks else "")
