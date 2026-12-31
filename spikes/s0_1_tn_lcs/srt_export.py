"""SRT subtitle exporter from Stage 5 aligned display spans for human-ear verification."""

from __future__ import annotations

from typing import Dict, List, Sequence

from .span_align import AlignedSpan, BeatTimelineSlot


def format_srt_timestamp(ms: int) -> str:
    """Format non-negative milliseconds as SRT timestamp HH:MM:SS,mmm."""
    clamped = max(0, int(ms))
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _clean_srt_line(text: str) -> str:
    """Collapse internal whitespace/newlines so embedded blank lines cannot break SRT framing."""
    return " ".join(text.split())


def build_beat_srt(
    beats: Sequence[BeatTimelineSlot],
    aligned_spans: Sequence[AlignedSpan],
) -> str:
    """Build a non-overlapping Beat-level SRT using acoustic [min_start, max_end] bounds.

    Uses each beat's spoken [min_start_ms, max_end_ms] clamped against adjacent cues so a human
    listening to the WAV in VLC/IINA/QuickTime can immediately hear any subtitle drift without
    overlapping cue artifacts.
    """
    spans_by_beat: Dict[str, List[AlignedSpan]] = {}
    for sp in aligned_spans:
        spans_by_beat.setdefault(sp.beat_id, []).append(sp)

    raw_cues: List[tuple[int, int, str]] = []
    for b in beats:
        display_line = _clean_srt_line(
            "".join(sp.display_text for sp in spans_by_beat.get(b.beat_id, []))
        )
        if not display_line:
            continue
        raw_cues.append((max(0, b.min_start_ms), max(0, b.max_end_ms), display_line))

    blocks: List[str] = []
    prev_end_ms = 0
    for idx, (raw_s, raw_e, line) in enumerate(raw_cues, start=1):
        start_ms = max(prev_end_ms, raw_s)
        end_ms = max(start_ms + 1, raw_e)
        if idx < len(raw_cues):
            next_start_ms = raw_cues[idx][0]
            if next_start_ms > start_ms:
                end_ms = min(end_ms, next_start_ms)
        prev_end_ms = end_ms
        blocks.append(
            f"{idx}\n{format_srt_timestamp(start_ms)} --> {format_srt_timestamp(end_ms)}\n{line}\n"
        )
    return "\n".join(blocks)


def build_span_srt(aligned_spans: Sequence[AlignedSpan]) -> str:
    """Build a non-overlapping fine-grained Span-level SRT for inspecting TN back-projection."""
    raw_cues: List[tuple[int, int, str]] = []
    for sp in aligned_spans:
        text = _clean_srt_line(sp.display_text)
        if not text or sp.token_count == 0:
            continue
        raw_cues.append((max(0, sp.start_ms), max(0, sp.end_ms), f"[{sp.span_id}] {text}"))

    blocks: List[str] = []
    prev_end_ms = 0
    for idx, (raw_s, raw_e, line) in enumerate(raw_cues, start=1):
        start_ms = max(prev_end_ms, raw_s)
        end_ms = max(start_ms + 1, raw_e)
        if idx < len(raw_cues):
            next_start_ms = raw_cues[idx][0]
            if next_start_ms > start_ms:
                end_ms = min(end_ms, next_start_ms)
        prev_end_ms = end_ms
        blocks.append(
            f"{idx}\n{format_srt_timestamp(start_ms)} --> {format_srt_timestamp(end_ms)}\n{line}\n"
        )
    return "\n".join(blocks)
