"""Stage 5 Aligner Token -> Span deterministic banded LCS back-projection & frame quantization.

Implements:
1. Word-level ASCII tokenization (never splits English/model tokens like 'gpt' or 'qwen3'
   into single letters that can cross-match 15s later), with pre-LCS longest-match adjacent
   ASCII subword merging (up to 8 subwords within 220ms, e.g. '4' + 'o' -> '4o', 'v'+'2'+'ray' -> 'v2ray').
2. Banded DP Longest Common Subsequence (LCS) with diagonal-proximity tie-breaking,
   designed for short chapter-level streams (< 300 tokens).
3. LNDS backward-inversion filter + two-pass stretched-duration & beat-median positional
   outlier guard so neither stretched nor cross-beat mismatched tokens collapse intermediate beats.
4. Pause-aware interpolation for leading/trailing silence, beat-boundary gaps, and
   multi-beat gaps + beat-scoped Span back-projection.
5. Seamless inter-beat pause ownership (midpoint clamp on genuine minor overlap),
   explicit chapter breathing_tail_ms / breathing_tail_frames separation for Stage 6 static hold,
   and cumulative boundary frame quantization.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# CJK ideograph (incl. Ext A) OR whole ASCII alphanumeric word/token
_ALIGN_TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9]+")


@dataclass(frozen=True)
class AlignerToken:
    """Single timestamped token returned by Qwen3-ForcedAligner."""

    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class SpanAlignInput:
    """Input span linking display text to its Stage 5 align_ref_text."""

    span_id: str
    beat_id: str
    display_text: str
    align_ref_text: str


@dataclass(frozen=True)
class RefToken:
    """Reference token tagged with owning beat_index, span_index, and normalized text."""

    beat_index: int
    beat_id: str
    span_index: int
    span_id: str
    text: str


@dataclass(frozen=True)
class MappedToken:
    """Reference token mapped to [start_ms, end_ms] via LCS match or interpolation."""

    beat_index: int
    beat_id: str
    span_index: int
    span_id: str
    text: str
    start_ms: int
    end_ms: int
    interpolated: bool


@dataclass(frozen=True)
class AlignedSpan:
    """Display span with back-projected timestamps from its spoken tokens."""

    span_id: str
    beat_id: str
    display_text: str
    align_ref_text: str
    start_ms: int
    end_ms: int
    token_count: int
    interpolated_token_count: int


@dataclass(frozen=True)
class BeatTimelineSlot:
    """Seamless beat timing, quantized frame count, and explicit breathing-tail hold."""

    beat_id: str
    min_start_ms: int
    max_end_ms: int
    slot_start_ms: int
    slot_end_ms: int
    slot_dur_ms: int
    start_frame: int
    end_frame: int
    frame_count: int
    breathing_tail_ms: int = 0
    breathing_tail_frames: int = 0


@dataclass(frozen=True)
class ChapterAlignmentResult:
    """Full Stage 5 alignment + span back-projection + frame quantization result."""

    chapter_id: str
    chapter_audio_dur_ms: int
    chapter_slot_dur_ms: int
    breathing_tail_ms: int
    breathing_tail_frames: int
    fps: int
    total_ref_tokens: int
    matched_tokens: int
    interpolated_tokens: int
    inversion_demotions: int
    forward_jump_demotions: int
    zero_frame_beats: int
    lcs_match_ratio: float
    interpolated_ratio: float
    alignment_degraded: bool
    mapped_tokens: List[MappedToken]
    aligned_spans: List[AlignedSpan]
    beats: List[BeatTimelineSlot]
    warnings: List[str] = field(default_factory=list)


def normalize_aligner_tokens(
    raw_tokens: Sequence[AlignerToken],
    ref_ascii_vocab: Optional[set[str]] = None,
    *,
    max_ascii_merge_gap_ms: int = 220,
) -> List[AlignerToken]:
    """Normalize aligner tokens to single CJK chars + whole lowercase ASCII words.

    If ref_ascii_vocab is provided, performs longest-match merging over up to 8 consecutive
    adjacent ASCII subword tokens (gap <= max_ascii_merge_gap_ms, default 220ms for slow
    letter-by-letter narration like G-P-T) whenever their concatenation matches a known
    reference ASCII word—even if the leading fragment also appears elsewhere in ref_ascii_vocab.
    """
    flat: List[AlignerToken] = []
    for tok in raw_tokens:
        pieces = [p.lower() if p.isascii() else p for p in _ALIGN_TOKEN_RE.findall(tok.text)]
        if not pieces:
            continue
        dur = max(0, tok.end_ms - tok.start_ms)
        total_weight = sum(len(p) for p in pieces)
        acc = 0
        for p in pieces:
            w = len(p)
            s = tok.start_ms + round(dur * acc / total_weight)
            acc += w
            e = tok.start_ms + round(dur * acc / total_weight)
            flat.append(AlignerToken(text=p, start_ms=s, end_ms=max(s, e)))

    if not ref_ascii_vocab or len(flat) < 2:
        return flat

    merged: List[AlignerToken] = []
    i = 0
    n = len(flat)
    while i < n:
        tok = flat[i]
        if tok.text.isascii():
            best_k = 0
            best_combined = tok.text
            combined = tok.text
            for k in range(1, min(8, n - i)):
                nxt = flat[i + k]
                if not nxt.text.isascii():
                    break
                if nxt.start_ms - flat[i + k - 1].end_ms > max_ascii_merge_gap_ms:
                    break
                combined += nxt.text
                if combined in ref_ascii_vocab:
                    best_k = k
                    best_combined = combined
            if best_k > 0:
                end_tok = flat[i + best_k]
                merged.append(
                    AlignerToken(
                        text=best_combined,
                        start_ms=tok.start_ms,
                        end_ms=max(tok.start_ms, end_tok.end_ms),
                    )
                )
                i += best_k + 1
                continue
        merged.append(tok)
        i += 1
    return merged


def build_ref_tokens_from_spans(
    beat_order: Sequence[str],
    spans: Sequence[SpanAlignInput],
) -> List[RefToken]:
    """Build CJK-char + whole-ASCII-word reference tokens tagged with beat_index and span_index."""
    beat_to_idx = {bid: idx for idx, bid in enumerate(beat_order)}
    ref_tokens: List[RefToken] = []
    for sp_idx, sp in enumerate(spans):
        if sp.beat_id not in beat_to_idx:
            raise ValueError(f"Span {sp.span_id!r} references unknown beat_id {sp.beat_id!r}.")
        b_idx = beat_to_idx[sp.beat_id]
        for piece in _ALIGN_TOKEN_RE.findall(sp.align_ref_text):
            norm = piece.lower() if piece.isascii() else piece
            ref_tokens.append(
                RefToken(
                    beat_index=b_idx,
                    beat_id=sp.beat_id,
                    span_index=sp_idx,
                    span_id=sp.span_id,
                    text=norm,
                )
            )
    return ref_tokens


def compute_banded_lcs_matches(
    ref_seq: Sequence[str],
    hyp_seq: Sequence[str],
    *,
    band_ratio: float = 0.20,
    min_band: int = 20,
) -> List[Tuple[int, int]]:
    """Compute position-banded DP LCS index pairs [(ref_idx, hyp_idx), ...] with diagonal tie-break.

    Note: Designed for KnowFlow's short chapter-level audio streams (< 300 tokens); allocates an
    (n + 1) x (m + 1) table (< 15ms in pure Python for n, m <= 300) while restricting match
    eligibility to +/- band around the proportional diagonal.
    """
    n, m = len(ref_seq), len(hyp_seq)
    if n == 0 or m == 0:
        return []

    band = max(min_band, int(max(n, m) * band_ratio), abs(n - m) + 5)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        r_tok = ref_seq[i]
        row = dp[i]
        next_row = dp[i + 1]
        center = round(i * m / n)
        j_lo = max(0, center - band)
        j_hi = min(m - 1, center + band)
        for j in range(m - 1, -1, -1):
            if j_lo <= j <= j_hi and r_tok == hyp_seq[j]:
                row[j] = next_row[j + 1] + 1
            else:
                a = next_row[j]
                b = row[j + 1]
                row[j] = a if a >= b else b

    pairs: List[Tuple[int, int]] = []
    i = j = 0
    while i < n and j < m:
        center = round(i * m / n)
        if abs(j - center) <= band and ref_seq[i] == hyp_seq[j] and dp[i][j] == dp[i + 1][j + 1] + 1:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] > dp[i][j + 1]:
            i += 1
        elif dp[i][j + 1] > dp[i + 1][j]:
            j += 1
        else:
            dist_skip_ref = abs(j - round((i + 1) * m / n))
            dist_skip_hyp = abs((j + 1) - center)
            if dist_skip_ref <= dist_skip_hyp:
                i += 1
            else:
                j += 1
    return pairs


def _lnds_indices(values: Sequence[int]) -> List[int]:
    """Return indices of the Longest Non-Decreasing Subsequence (O(N log N))."""
    n = len(values)
    if n == 0:
        return []
    tails: List[int] = []
    tail_idx: List[int] = []
    prev = [-1] * n

    for i, val in enumerate(values):
        pos = bisect.bisect_right(tails, val)
        if pos == len(tails):
            tails.append(val)
            tail_idx.append(i)
        else:
            tails[pos] = val
            tail_idx[pos] = i
        if pos > 0:
            prev[i] = tail_idx[pos - 1]

    res: List[int] = []
    cur = tail_idx[-1]
    while cur != -1:
        res.append(cur)
        cur = prev[cur]
    res.reverse()
    return res


def _estimate_avg_token_ms(matched_map: Dict[int, AlignerToken], default_ms: int = 180) -> int:
    durs = [max(20, t.end_ms - t.start_ms) for t in matched_map.values() if t.end_ms > t.start_ms]
    if not durs:
        return default_ms
    durs.sort()
    return int(durs[len(durs) // 2])


def align_chapter_spans(
    *,
    chapter_id: str,
    beat_order: Sequence[str],
    spans: Sequence[SpanAlignInput],
    aligner_tokens: Sequence[AlignerToken],
    chapter_audio_dur_ms: int,
    chapter_visual_min_dur_ms: int = 0,
    fps: int = 30,
) -> ChapterAlignmentResult:
    """Align chapter spans via banded LCS + LNDS + positional outlier guard + cumulative frames."""
    if not beat_order or not spans:
        raise ValueError("beat_order and spans must not be empty.")
    if chapter_audio_dur_ms <= 0:
        raise ValueError(f"chapter_audio_dur_ms must be > 0, got {chapter_audio_dur_ms}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    ref_tokens = build_ref_tokens_from_spans(beat_order, spans)
    if not ref_tokens:
        raise ValueError("spans produced zero alignable tokens.")

    ref_ascii_vocab = {t.text for t in ref_tokens if t.text.isascii()}
    norm_hyp = normalize_aligner_tokens(aligner_tokens, ref_ascii_vocab=ref_ascii_vocab)
    pairs = compute_banded_lcs_matches(
        [t.text for t in ref_tokens],
        [t.text for t in norm_hyp],
    )

    n_ref = len(ref_tokens)
    warnings: List[str] = []

    # 1) Filter backward timestamp inversions via LNDS
    clamped_pairs: List[Tuple[int, AlignerToken]] = []
    for r_idx, h_idx in pairs:
        hyp = norm_hyp[h_idx]
        s = max(0, min(chapter_audio_dur_ms, hyp.start_ms))
        e = max(s, min(chapter_audio_dur_ms, hyp.end_ms))
        clamped_pairs.append((r_idx, AlignerToken(text=hyp.text, start_ms=s, end_ms=e)))

    keep_indices = set(_lnds_indices([tok.start_ms for _, tok in clamped_pairs]))
    surviving: List[Tuple[int, AlignerToken]] = [
        clamped_pairs[p_idx] for p_idx in range(len(clamped_pairs)) if p_idx in keep_indices
    ]
    inversion_demotions = len(clamped_pairs) - len(surviving)
    if inversion_demotions > 0:
        warnings.append(
            f"ALIGNER_TIMESTAMP_INVERSIONS: demoted {inversion_demotions} non-monotonic token(s) via LNDS."
        )

    # 2) Two-pass forward-jump & beat-level positional outlier guard:
    #    Pass A demotes abnormally stretched tokens FIRST so they cannot skew beat medians;
    #    Pass B demotes normal-duration tokens cross-matched far from their beat's median.
    matched_map: Dict[int, AlignerToken] = {r_idx: tok for r_idx, tok in surviving}
    avg_tok_ms = _estimate_avg_token_ms(matched_map)
    forward_jump_demotions = 0

    if len(surviving) >= 3:
        pass_a: List[Tuple[int, AlignerToken]] = []
        for r_idx, tok in surviving:
            if tok.end_ms - tok.start_ms > max(2500, avg_tok_ms * 12):
                forward_jump_demotions += 1
                continue
            pass_a.append((r_idx, tok))

        beat_ref_counts: Dict[int, int] = {}
        for rt in ref_tokens:
            beat_ref_counts[rt.beat_index] = beat_ref_counts.get(rt.beat_index, 0) + 1
        beat_mids: Dict[int, List[int]] = {}
        for r_idx, tok in pass_a:
            beat_mids.setdefault(ref_tokens[r_idx].beat_index, []).append((tok.start_ms + tok.end_ms) // 2)
        beat_medians: Dict[int, int] = {}
        for b_idx, mids in beat_mids.items():
            if len(mids) >= 3:
                mids_sorted = sorted(mids)
                beat_medians[b_idx] = mids_sorted[len(mids_sorted) // 2]

        # Handle 2-token remaining beats (e.g., 3-token beat after Pass A dropped 1 stretched token)
        # when the two remaining tokens are far apart: anchor against adjacent beat's median.
        for b_idx, mids in beat_mids.items():
            if b_idx in beat_medians or len(mids) != 2:
                continue
            expected_half_span = max(3000, int(beat_ref_counts[b_idx] * avg_tok_ms * 1.5))
            if abs(mids[1] - mids[0]) <= expected_half_span:
                continue
            expected_anchor: Optional[int] = None
            if (b_idx - 1) in beat_medians:
                expected_anchor = beat_medians[b_idx - 1] + (
                    (beat_ref_counts[b_idx - 1] + beat_ref_counts[b_idx]) * avg_tok_ms // 2
                )
            elif (b_idx + 1) in beat_medians:
                expected_anchor = beat_medians[b_idx + 1] - (
                    (beat_ref_counts[b_idx + 1] + beat_ref_counts[b_idx]) * avg_tok_ms // 2
                )
            if expected_anchor is not None:
                d0 = abs(mids[0] - expected_anchor)
                d1 = abs(mids[1] - expected_anchor)
                if d0 <= expected_half_span < d1:
                    beat_medians[b_idx] = mids[0]
                elif d1 <= expected_half_span < d0:
                    beat_medians[b_idx] = mids[1]

        filtered_map: Dict[int, AlignerToken] = {}
        for r_idx, tok in pass_a:
            b_idx = ref_tokens[r_idx].beat_index
            if b_idx in beat_medians:
                mid = (tok.start_ms + tok.end_ms) // 2
                expected_half_span = max(3000, int(beat_ref_counts[b_idx] * avg_tok_ms * 1.5))
                if abs(mid - beat_medians[b_idx]) > expected_half_span:
                    forward_jump_demotions += 1
                    continue
            filtered_map[r_idx] = tok
        matched_map = filtered_map
        if forward_jump_demotions > 0:
            warnings.append(
                f"ALIGNER_FORWARD_JUMP_OUTLIER: demoted {forward_jump_demotions} stretched/cross-beat outlier token(s)."
            )

    mapped: List[Optional[MappedToken]] = [None] * n_ref
    for r_idx, hyp_tok in matched_map.items():
        rt = ref_tokens[r_idx]
        mapped[r_idx] = MappedToken(
            beat_index=rt.beat_index,
            beat_id=rt.beat_id,
            span_index=rt.span_index,
            span_id=rt.span_id,
            text=rt.text,
            start_ms=hyp_tok.start_ms,
            end_ms=hyp_tok.end_ms,
            interpolated=False,
        )

    # Pause-aware interpolation for leading/trailing silence, single-beat, and multi-beat gaps
    idx = 0
    while idx < n_ref:
        if mapped[idx] is not None:
            idx += 1
            continue
        gap_start = idx
        while idx < n_ref and mapped[idx] is None:
            idx += 1
        gap_end = idx
        gap_len = gap_end - gap_start

        left_tok = mapped[gap_start - 1] if gap_start > 0 else None
        right_tok = mapped[gap_end] if gap_end < n_ref else None
        left_ms = left_tok.end_ms if left_tok is not None else 0
        right_ms = right_tok.start_ms if right_tok is not None else chapter_audio_dur_ms
        if right_ms < left_ms:
            right_ms = left_ms

        gap_first_beat = ref_tokens[gap_start].beat_index
        gap_last_beat = ref_tokens[gap_end - 1].beat_index
        est_gap_dur = int(gap_len * avg_tok_ms)
        avail_dur = right_ms - left_ms

        interp_left = left_ms
        interp_right = right_ms
        single_beat_gap = gap_first_beat == gap_last_beat

        if left_tok is None and right_tok is not None:
            if single_beat_gap and avail_dur > est_gap_dur:
                interp_left = max(left_ms, right_ms - est_gap_dur)
        elif right_tok is None and left_tok is not None:
            if single_beat_gap and avail_dur > est_gap_dur:
                interp_right = min(right_ms, left_ms + est_gap_dur)
        elif single_beat_gap and left_tok is not None and right_tok is not None:
            if left_tok.beat_index < gap_first_beat and right_tok.beat_index == gap_last_beat:
                if avail_dur > est_gap_dur:
                    interp_left = max(left_ms, right_ms - est_gap_dur)
            elif left_tok.beat_index == gap_first_beat and right_tok.beat_index > gap_last_beat:
                if avail_dur > est_gap_dur:
                    interp_right = min(right_ms, left_ms + est_gap_dur)

        span_ms = max(0, interp_right - interp_left)
        for k in range(gap_len):
            rt = ref_tokens[gap_start + k]
            s = max(0, min(chapter_audio_dur_ms, interp_left + round(span_ms * k / gap_len)))
            e = max(s, min(chapter_audio_dur_ms, interp_left + round(span_ms * (k + 1) / gap_len)))
            mapped[gap_start + k] = MappedToken(
                beat_index=rt.beat_index,
                beat_id=rt.beat_id,
                span_index=rt.span_index,
                span_id=rt.span_id,
                text=rt.text,
                start_ms=s,
                end_ms=e,
                interpolated=True,
            )

    final_mapped: List[MappedToken] = []
    prev_start = 0
    for tok in mapped:
        assert tok is not None
        s = min(max(prev_start, tok.start_ms), chapter_audio_dur_ms)
        e = min(max(s, tok.end_ms), chapter_audio_dur_ms)
        final_mapped.append(
            MappedToken(
                beat_index=tok.beat_index,
                beat_id=tok.beat_id,
                span_index=tok.span_index,
                span_id=tok.span_id,
                text=tok.text,
                start_ms=s,
                end_ms=e,
                interpolated=tok.interpolated,
            )
        )
        prev_start = s

    # Beat-scoped Span back-projection
    tokens_by_span: Dict[int, List[MappedToken]] = {}
    first_spoken_by_beat: Dict[str, int] = {}
    for mt in final_mapped:
        tokens_by_span.setdefault(mt.span_index, []).append(mt)
        if mt.beat_id not in first_spoken_by_beat:
            first_spoken_by_beat[mt.beat_id] = mt.start_ms

    aligned_spans: List[AlignedSpan] = []
    last_end_by_beat: Dict[str, int] = {}
    for sp_idx, sp in enumerate(spans):
        stoks = tokens_by_span.get(sp_idx, [])
        if stoks:
            sp_s = stoks[0].start_ms
            sp_e = max(t.end_ms for t in stoks)
            interp_cnt = sum(1 for t in stoks if t.interpolated)
            last_end_by_beat[sp.beat_id] = max(last_end_by_beat.get(sp.beat_id, 0), sp_e)
        else:
            anchor = last_end_by_beat.get(sp.beat_id, first_spoken_by_beat.get(sp.beat_id, 0))
            sp_s = anchor
            sp_e = anchor
            interp_cnt = 0
        aligned_spans.append(
            AlignedSpan(
                span_id=sp.span_id,
                beat_id=sp.beat_id,
                display_text=sp.display_text,
                align_ref_text=sp.align_ref_text,
                start_ms=sp_s,
                end_ms=sp_e,
                token_count=len(stoks),
                interpolated_token_count=interp_cnt,
            )
        )

    beat_raw_bounds: List[Tuple[str, int, int]] = []
    for b_idx, beat_id in enumerate(beat_order):
        btoks = [t for t in final_mapped if t.beat_index == b_idx]
        if not btoks:
            raise ValueError(f"Beat {beat_id!r} has zero alignable tokens.")
        beat_raw_bounds.append((beat_id, btoks[0].start_ms, max(t.end_ms for t in btoks)))

    chapter_slot_dur_ms = max(chapter_audio_dur_ms, chapter_visual_min_dur_ms)
    breathing_tail_ms = max(0, chapter_slot_dur_ms - chapter_audio_dur_ms)
    audio_end_frame = round(chapter_audio_dur_ms * fps / 1000)
    total_chapter_frames = round(chapter_slot_dur_ms * fps / 1000)
    breathing_tail_frames = max(0, total_chapter_frames - audio_end_frame)

    n_beats = len(beat_raw_bounds)
    slot_starts: List[int] = [0] * n_beats
    slot_ends: List[int] = [0] * n_beats

    slot_starts[0] = 0
    for i in range(1, n_beats):
        prev_max_end = beat_raw_bounds[i - 1][2]
        cur_min_start = beat_raw_bounds[i][1]
        cur_max_end = beat_raw_bounds[i][2]
        if cur_min_start < prev_max_end:
            midpoint = (prev_max_end + cur_min_start) // 2
            boundary = max(slot_starts[i - 1], min(midpoint, cur_max_end))
            warnings.append(
                f"BEAT_OVERLAP_DETECTED: {beat_raw_bounds[i][0]}.min_start({cur_min_start}ms) < "
                f"{beat_raw_bounds[i-1][0]}.max_end({prev_max_end}ms); clamping boundary to midpoint {boundary}ms."
            )
        else:
            boundary = max(slot_starts[i - 1], cur_min_start)
        boundary = min(boundary, chapter_slot_dur_ms)
        slot_ends[i - 1] = boundary
        slot_starts[i] = boundary
    slot_ends[-1] = chapter_slot_dur_ms

    # Cumulative boundary frame quantization
    beats_out: List[BeatTimelineSlot] = []
    prev_end_frame = 0
    zero_frame_beats = 0
    for i, (beat_id, min_s, max_e) in enumerate(beat_raw_bounds):
        end_frame = max(prev_end_frame, round(slot_ends[i] * fps / 1000))
        frame_count = end_frame - prev_end_frame
        if frame_count == 0:
            zero_frame_beats += 1
            warnings.append(
                f"ZERO_FRAME_BEAT: {beat_id} quantized to 0 frames (slot_dur_ms={slot_ends[i] - slot_starts[i]})."
            )
        is_last = i == n_beats - 1
        b_tail_ms = min(slot_ends[i] - slot_starts[i], breathing_tail_ms) if is_last else 0
        b_tail_frames = min(frame_count, breathing_tail_frames) if is_last else 0
        beats_out.append(
            BeatTimelineSlot(
                beat_id=beat_id,
                min_start_ms=min_s,
                max_end_ms=max_e,
                slot_start_ms=slot_starts[i],
                slot_end_ms=slot_ends[i],
                slot_dur_ms=slot_ends[i] - slot_starts[i],
                start_frame=prev_end_frame,
                end_frame=end_frame,
                frame_count=frame_count,
                breathing_tail_ms=b_tail_ms,
                breathing_tail_frames=b_tail_frames,
            )
        )
        prev_end_frame = end_frame

    assert sum(b.slot_dur_ms for b in beats_out) == chapter_slot_dur_ms
    assert sum(b.frame_count for b in beats_out) == total_chapter_frames

    matched_count = len(matched_map)
    interp_count = n_ref - matched_count
    lcs_ratio = matched_count / n_ref
    interp_ratio = interp_count / n_ref
    degraded = (lcs_ratio < 0.95) or (interp_ratio > 0.15)

    return ChapterAlignmentResult(
        chapter_id=chapter_id,
        chapter_audio_dur_ms=chapter_audio_dur_ms,
        chapter_slot_dur_ms=chapter_slot_dur_ms,
        breathing_tail_ms=breathing_tail_ms,
        breathing_tail_frames=breathing_tail_frames,
        fps=fps,
        total_ref_tokens=n_ref,
        matched_tokens=matched_count,
        interpolated_tokens=interp_count,
        inversion_demotions=inversion_demotions,
        forward_jump_demotions=forward_jump_demotions,
        zero_frame_beats=zero_frame_beats,
        lcs_match_ratio=lcs_ratio,
        interpolated_ratio=interp_ratio,
        alignment_degraded=degraded,
        mapped_tokens=final_mapped,
        aligned_spans=aligned_spans,
        beats=beats_out,
        warnings=warnings,
    )
