"""Stage 5: Forced alignment, span back-projection, SmartSub ASS/SRT generation & `05_timeline_compiled.json`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import ValidationError

from backend.core.smartsub import (
    build_chapter_ass,
    build_chapter_smartsubs,
    build_chapter_srt,
    build_full_ass,
    build_full_srt,
)
from backend.core.span_align import AlignedSpan, BeatTimelineSlot, SpanAlignInput, align_chapter_spans
from backend.core.storage import (
    atomic_write_json,
    atomic_write_text,
    canonical_json_hash,
    sha256_file,
)
from backend.core.telemetry import CostGuard, TelemetryRecorder
from backend.providers.asr import (
    DEFAULT_QWEN_ALIGNER_MODEL,
    AsrAlignerProvider,
    AsrError,
    Qwen3ForcedAlignerAdapter,
    SyntheticDevAlignerAdapter,
    validate_asr_endpoint_url,
)
from backend.schemas.script import CompiledChapterScriptSchema, ScriptCompiledArtifact
from backend.schemas.storyboard import StoryboardCompiledArtifact
from backend.schemas.subtitle_style import SubtitleStyleConfig, load_subtitle_style
from backend.schemas.timeline import (
    AlignedSpanSchema,
    BeatTimelineSlotSchema,
    ChapterTimelineSchema,
    TimelineCompiledArtifact,
)
from backend.stages.s4_voice import ChapterVoiceArtifact, VoiceManifestArtifact

ALIGN_CHECKPOINT_REL = "subtitles/.align_checkpoint.json"
PROD_SEVERE_DEGRADED_LCS_FLOOR = 0.80


class TimelineStageError(RuntimeError):
    """Structured Stage 5 failure error."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _check_safe_project_path(
    target_path: Path,
    *,
    project_dir: Path,
    error_code: str,
    label: str,
) -> Path:
    """Ensure target_path and all intermediate components inside project_dir are non-symlink and contained."""
    proj_resolved = project_dir.resolve()
    try:
        rel = target_path.relative_to(project_dir)
    except ValueError as exc:
        raise TimelineStageError(
            error_code,
            f"{label} escapes project_dir: {target_path}",
        ) from exc

    if any(part == ".." for part in rel.parts):
        raise TimelineStageError(error_code, f"{label} contains '..' traversal: {rel.as_posix()}")

    cur = project_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise TimelineStageError(
                error_code,
                f"Refusing to access {label} through symlink: {rel.as_posix()}",
            )

    resolved = target_path.resolve()
    if resolved != proj_resolved and proj_resolved not in resolved.parents:
        raise TimelineStageError(
            error_code,
            f"{label} resolves outside project_dir: {rel.as_posix()}",
        )
    return resolved


def _compute_chapter_align_cache_key(
    *,
    script_ch: CompiledChapterScriptSchema,
    voice_ch: ChapterVoiceArtifact,
    chapter_visual_min_dur_ms: int,
    fps: int,
    provider_name: str,
    provider_model: str,
    language: str,
) -> str:
    spans_sig = [
        [sp.span_id, sp.beat_id, sp.display_text, sp.spoken_text]
        for b in script_ch.beats
        for sp in b.spans
    ]
    return canonical_json_hash(
        {
            "chapter_id": script_ch.chapter_id,
            "audio_hash": script_ch.audio_hash,
            "wav_sha256": voice_ch.wav_sha256,
            "duration_ms": voice_ch.duration_ms,
            "chapter_visual_min_dur_ms": chapter_visual_min_dur_ms,
            "fps": fps,
            "provider": provider_name,
            "model": provider_model,
            "language": language,
            "spans": spans_sig,
        }
    )


def _chapter_passes_quality_gates(
    ch: ChapterTimelineSchema,
    *,
    prod: bool,
    strict_align: bool,
) -> Tuple[bool, Optional[Tuple[str, str]]]:
    if strict_align and ch.alignment_degraded:
        return (
            False,
            (
                "ALIGNMENT_DEGRADED",
                f"Chapter {ch.chapter_id} alignment degraded under --strict-align "
                f"(lcs_match_ratio={ch.lcs_match_ratio:.4f}, interpolated_ratio={ch.interpolated_ratio:.4f}).",
            ),
        )
    if prod and ch.lcs_match_ratio < PROD_SEVERE_DEGRADED_LCS_FLOOR:
        return (
            False,
            (
                "ALIGNMENT_DEGRADED_SEVERE",
                f"Chapter {ch.chapter_id} severe alignment degradation under --prod "
                f"(lcs_match_ratio={ch.lcs_match_ratio:.4f} < {PROD_SEVERE_DEGRADED_LCS_FLOOR:.2f}).",
            ),
        )
    if strict_align and any(w.startswith("ZERO_FRAME_BEAT:") for w in ch.warnings):
        return (
            False,
            (
                "ZERO_FRAME_BEAT",
                f"Chapter {ch.chapter_id} has zero-frame beat(s) under --strict-align.",
            ),
        )
    return True, None


def _load_checkpoint_entries(
    checkpoint_path: Path,
    *,
    project_dir: Path,
    expected_job_id: Optional[str] = None,
) -> Dict[str, Tuple[str, ChapterTimelineSchema]]:
    """Load per-chapter incremental checkpoints from `subtitles/.align_checkpoint.json` (fail-safe)."""
    if checkpoint_path.is_symlink() or checkpoint_path.parent.is_symlink() or not checkpoint_path.is_file():
        return {}
    proj_resolved = project_dir.resolve()
    try:
        resolved_cp = checkpoint_path.resolve()
    except OSError:
        return {}
    if proj_resolved not in resolved_cp.parents:
        return {}
    try:
        raw = json.loads(resolved_cp.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    if expected_job_id is not None and raw.get("job_id") != expected_job_id:
        return {}
    raw_chapters = raw.get("chapters")
    if not isinstance(raw_chapters, dict):
        return {}
    loaded: Dict[str, Tuple[str, ChapterTimelineSchema]] = {}
    for ch_id, entry in raw_chapters.items():
        if not isinstance(ch_id, str) or not isinstance(entry, dict):
            continue
        cache_key = entry.get("cache_key")
        timeline_raw = entry.get("timeline")
        if not isinstance(cache_key, str) or not isinstance(timeline_raw, dict):
            continue
        try:
            parsed = ChapterTimelineSchema.model_validate(timeline_raw)
            if parsed.chapter_id == ch_id:
                loaded[ch_id] = (cache_key, parsed)
        except Exception:
            continue
    return loaded


def _persist_checkpoint(
    checkpoint_path: Path,
    *,
    project_dir: Path,
    job_id: str,
    entries_by_id: Dict[str, Tuple[str, ChapterTimelineSchema]],
) -> None:
    _check_safe_project_path(
        checkpoint_path,
        project_dir=project_dir,
        error_code="ALIGN_CHECKPOINT_SYMLINK",
        label="align checkpoint",
    )
    payload = {
        "schema_version": "1.0",
        "job_id": job_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "chapters": {
            ch_id: {
                "cache_key": cache_key,
                "timeline": ch_timeline.model_dump(mode="json"),
            }
            for ch_id, (cache_key, ch_timeline) in entries_by_id.items()
        },
    }
    atomic_write_json(checkpoint_path, payload)


def compile_timeline_stage(
    script_artifact: ScriptCompiledArtifact,
    voice_manifest: VoiceManifestArtifact,
    *,
    project_dir: Path,
    provider: AsrAlignerProvider,
    storyboard_artifact: Optional[StoryboardCompiledArtifact] = None,
    subtitle_style: Optional[SubtitleStyleConfig] = None,
    fps: int = 30,
    language: str = "zh",
    prod: bool = False,
    strict_align: bool = False,
    force: bool = False,
    telemetry: Optional[TelemetryRecorder] = None,
) -> TimelineCompiledArtifact:
    """Run Stage 5 forced alignment + span back-projection + SmartSub ASS/SRT generation."""
    t0 = time.monotonic()
    proj_dir = Path(project_dir)

    # --- 1. Zero-side-effect preflight checks BEFORE creating directories or calling ASR ---
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 24 or fps > 60:
        raise TimelineStageError("ALIGN_INVALID_FPS", f"fps must be an integer in [24, 60], got {fps!r}")

    if prod and provider.name == "synthetic_dev":
        raise AsrError(
            "SYNTHETIC_ALIGNER_FORBIDDEN_IN_PROD",
            "SyntheticDevAlignerAdapter is strictly dev-only and forbidden when --prod is enabled.",
        )

    if prod and (
        voice_manifest.provider == "edge_tts"
        or any(ch.provider == "edge_tts" for ch in voice_manifest.chapters)
    ):
        raise TimelineStageError(
            "EDGE_TTS_VOICE_FORBIDDEN_IN_PROD",
            "Voice manifest contains dev-only edge_tts audio, which is forbidden when --prod is enabled.",
        )

    if provider.name == "qwen3_aligner":
        api_url = (getattr(provider, "api_url", "") or "").strip()
        if not api_url:
            raise AsrError(
                "ASR_ENDPOINT_MISSING",
                "QWEN_ALIGNER_API_URL (or --api-url) is required for qwen3_aligner.",
            )
        validate_asr_endpoint_url(
            api_url,
            allow_local_http=bool(getattr(provider, "allow_local_http", False)),
        )

    if script_artifact.job_id != voice_manifest.job_id:
        raise TimelineStageError(
            "ALIGN_JOB_ID_MISMATCH",
            f"job_id mismatch between script ({script_artifact.job_id!r}) and voice ({voice_manifest.job_id!r}).",
        )

    script_ch_ids = [c.chapter_id for c in script_artifact.chapters]
    voice_ch_ids = [c.chapter_id for c in voice_manifest.chapters]
    if script_ch_ids != voice_ch_ids:
        raise TimelineStageError(
            "ALIGN_CHAPTER_MISMATCH",
            f"Chapter list mismatch between script {script_ch_ids} and voice {voice_ch_ids}.",
        )

    voice_by_id: Dict[str, ChapterVoiceArtifact] = {c.chapter_id: c for c in voice_manifest.chapters}
    visual_min_by_id: Dict[str, int] = {}
    if storyboard_artifact is not None:
        if storyboard_artifact.job_id != script_artifact.job_id:
            raise TimelineStageError(
                "ALIGN_JOB_ID_MISMATCH",
                f"job_id mismatch between script ({script_artifact.job_id!r}) and storyboard ({storyboard_artifact.job_id!r}).",
            )
        sb_ids = {c.chapter_id for c in storyboard_artifact.chapters}
        if sb_ids != set(script_ch_ids):
            raise TimelineStageError(
                "ALIGN_STORYBOARD_CHAPTER_MISMATCH",
                f"Chapter set mismatch between script {sorted(script_ch_ids)} and storyboard {sorted(sb_ids)}.",
            )
        for sb_ch in storyboard_artifact.chapters:
            visual_min_by_id[sb_ch.chapter_id] = sum(b.primitive_min_dur_ms for b in sb_ch.beats)

    style = subtitle_style if subtitle_style is not None else load_subtitle_style()

    # Verify every WAV file's containment, non-symlink status, existence, and SHA-256 up front
    verified_wavs: Dict[str, Path] = {}
    for script_ch in script_artifact.chapters:
        voice_ch = voice_by_id[script_ch.chapter_id]
        if voice_ch.audio_hash != script_ch.audio_hash:
            raise TimelineStageError(
                "ALIGN_AUDIO_HASH_MISMATCH",
                f"Chapter {script_ch.chapter_id} audio_hash mismatch between script and voice manifest; re-run Stage 4 voice.",
            )
        wav_rel = voice_ch.wav_path
        if Path(wav_rel).is_absolute():
            raise TimelineStageError(
                "ALIGN_WAV_SYMLINK_ESCAPE",
                f"Chapter {script_ch.chapter_id} wav_path must be relative, got {wav_rel!r}",
            )
        wav_candidate = proj_dir / wav_rel
        wav_resolved = _check_safe_project_path(
            wav_candidate,
            project_dir=proj_dir,
            error_code="ALIGN_WAV_SYMLINK_ESCAPE",
            label=f"chapter WAV {wav_rel}",
        )
        if not wav_resolved.is_file():
            raise TimelineStageError(
                "ALIGN_WAV_MISSING",
                f"Chapter {script_ch.chapter_id} WAV file not found: {wav_rel}",
            )
        actual_sha = sha256_file(wav_resolved)
        if actual_sha != voice_ch.wav_sha256:
            raise TimelineStageError(
                "ALIGN_WAV_SHA256_MISMATCH",
                f"Chapter {script_ch.chapter_id} WAV SHA-256 mismatch (expected {voice_ch.wav_sha256[:12]}, got {actual_sha[:12]}).",
            )
        verified_wavs[script_ch.chapter_id] = wav_resolved

    # Verify output directory & output file targets are symlink-safe BEFORE creating directories
    subtitles_dir = proj_dir / "subtitles"
    timeline_path = proj_dir / "05_timeline_compiled.json"
    checkpoint_path = proj_dir / ALIGN_CHECKPOINT_REL
    _check_safe_project_path(
        subtitles_dir,
        project_dir=proj_dir,
        error_code="SUBTITLE_DIR_SYMLINK_ESCAPE",
        label="subtitles directory",
    )
    _check_safe_project_path(
        timeline_path,
        project_dir=proj_dir,
        error_code="TIMELINE_SYMLINK_ESCAPE",
        label="05_timeline_compiled.json",
    )
    _check_safe_project_path(
        checkpoint_path,
        project_dir=proj_dir,
        error_code="ALIGN_CHECKPOINT_SYMLINK",
        label="align checkpoint",
    )
    for target_rel in (
        "subtitles/full.ass",
        "subtitles/full.srt",
        *[f"subtitles/{ch_id}.ass" for ch_id in script_ch_ids],
        *[f"subtitles/{ch_id}.srt" for ch_id in script_ch_ids],
    ):
        _check_safe_project_path(
            proj_dir / target_rel,
            project_dir=proj_dir,
            error_code="SUBTITLE_FILE_SYMLINK_ESCAPE",
            label=target_rel,
        )

    # --- 2. Preflight passed; prepare output dir & preload valid incremental checkpoints ---
    proj_dir.mkdir(parents=True, exist_ok=True)
    subtitles_dir.mkdir(parents=True, exist_ok=True)

    provider_model = str(getattr(provider, "model", DEFAULT_QWEN_ALIGNER_MODEL))
    existing_cp = (
        {}
        if force
        else _load_checkpoint_entries(
            checkpoint_path, project_dir=proj_dir, expected_job_id=script_artifact.job_id
        )
    )

    expected_cache_keys: Dict[str, str] = {}
    for script_ch in script_artifact.chapters:
        voice_ch = voice_by_id[script_ch.chapter_id]
        expected_cache_keys[script_ch.chapter_id] = _compute_chapter_align_cache_key(
            script_ch=script_ch,
            voice_ch=voice_ch,
            chapter_visual_min_dur_ms=visual_min_by_id.get(script_ch.chapter_id, 0),
            fps=fps,
            provider_name=provider.name,
            provider_model=provider_model,
            language=language,
        )

    # Pre-populate checkpoint_entries with still-valid chapters so editing ch01 + crashing never wipes ch02
    checkpoint_entries: Dict[str, Tuple[str, ChapterTimelineSchema]] = {}
    if not force:
        for ch_id, expected_key in expected_cache_keys.items():
            prior = existing_cp.get(ch_id)
            if prior is None:
                continue
            prior_key, prior_timeline = prior
            if prior_key != expected_key:
                continue
            ok, _ = _chapter_passes_quality_gates(
                prior_timeline, prod=prod, strict_align=strict_align
            )
            if ok:
                checkpoint_entries[ch_id] = (prior_key, prior_timeline)

    compiled_chapters: List[ChapterTimelineSchema] = []

    for script_ch in script_artifact.chapters:
        ch_id = script_ch.chapter_id
        voice_ch = voice_by_id[ch_id]
        wav_abs = verified_wavs[ch_id]
        cache_key = expected_cache_keys[ch_id]

        cached_pair = checkpoint_entries.get(ch_id)
        if cached_pair is not None and cached_pair[0] == cache_key:
            prior_tl = cached_pair[1]
            # Re-render SmartSub cues locally from cached ASR timestamps so style changes cost $0 ASR
            cached_beats = [
                BeatTimelineSlot(
                    beat_id=b.beat_id,
                    min_start_ms=b.min_start_ms,
                    max_end_ms=b.max_end_ms,
                    slot_start_ms=b.slot_start_ms,
                    slot_end_ms=b.slot_end_ms,
                    slot_dur_ms=b.slot_dur_ms,
                    start_frame=b.start_frame,
                    end_frame=b.end_frame,
                    frame_count=b.frame_count,
                    breathing_tail_ms=b.breathing_tail_ms,
                    breathing_tail_frames=b.breathing_tail_frames,
                )
                for b in prior_tl.beats
            ]
            cached_spans = [
                AlignedSpan(
                    span_id=sp.span_id,
                    beat_id=sp.beat_id,
                    display_text=sp.display_text,
                    align_ref_text=sp.align_ref_text,
                    start_ms=sp.start_ms,
                    end_ms=sp.end_ms,
                    token_count=sp.token_count,
                    interpolated_token_count=sp.interpolated_token_count,
                )
                for sp in prior_tl.aligned_spans
            ]
            cues, max_lines_by_beat, sub_warnings = build_chapter_smartsubs(
                beats=cached_beats,
                aligned_spans=cached_spans,
                style=style,
                chapter_slot_dur_ms=prior_tl.chapter_slot_dur_ms,
            )
            base_warnings = [
                w for w in prior_tl.warnings if not w.startswith("SMARTSUB_ATOMIC_OVERFLOW_WARN:")
            ]
            ch_timeline = prior_tl.model_copy(
                update={
                    "beats": [
                        b.model_copy(update={"max_subtitle_lines": max_lines_by_beat.get(b.beat_id, 1)})
                        for b in prior_tl.beats
                    ],
                    "subtitles": cues,
                    "warnings": base_warnings + list(sub_warnings),
                }
            )
            atomic_write_text(
                subtitles_dir / f"{ch_id}.ass",
                build_chapter_ass(
                    ch_timeline.subtitles,
                    style,
                    title=f"{script_artifact.job_id} - {ch_id}",
                ),
            )
            atomic_write_text(
                subtitles_dir / f"{ch_id}.srt",
                build_chapter_srt(ch_timeline.subtitles),
            )
            compiled_chapters.append(ch_timeline)
            checkpoint_entries[ch_id] = (cache_key, ch_timeline)
            if telemetry is not None:
                telemetry.record_event("s5_chapter_cache_hit", {"chapter_id": ch_id})
            continue

        # ADR-003: Always construct align_ref_text directly from spans[].spoken_text (never reverse-strip TTS text)
        beat_order = [b.beat_id for b in script_ch.beats]
        span_inputs = [
            SpanAlignInput(
                span_id=sp.span_id,
                beat_id=sp.beat_id,
                display_text=sp.display_text,
                align_ref_text=sp.spoken_text,
            )
            for b in script_ch.beats
            for sp in b.spans
        ]
        chapter_align_ref_text = "\n".join(
            "".join(sp.spoken_text for sp in b.spans) for b in script_ch.beats
        )

        align_res = provider.align_chapter(
            wav_abs,
            chapter_align_ref_text,
            language=language,
            prod=prod,
        )

        if (
            telemetry is not None
            and telemetry.cost_guard is not None
            and align_res.cost_usd > 0
            and getattr(provider, "cost_guard", None) is not telemetry.cost_guard
        ):
            telemetry.cost_guard.record_actual(
                category="asr",
                operation=f"align_{ch_id}",
                provider=align_res.provider,
                model=align_res.model,
                actual_usd=align_res.cost_usd,
                unit_type="chapters",
            )

        ch_align = align_chapter_spans(
            chapter_id=ch_id,
            beat_order=beat_order,
            spans=span_inputs,
            aligner_tokens=align_res.tokens,
            chapter_audio_dur_ms=voice_ch.duration_ms,
            chapter_visual_min_dur_ms=visual_min_by_id.get(ch_id, 0),
            fps=fps,
        )

        cues, max_lines_by_beat, sub_warnings = build_chapter_smartsubs(
            beats=ch_align.beats,
            aligned_spans=ch_align.aligned_spans,
            style=style,
            chapter_slot_dur_ms=ch_align.chapter_slot_dur_ms,
        )

        ch_warnings: List[str] = list(align_res.warnings) + list(ch_align.warnings) + list(sub_warnings)
        if ch_align.alignment_degraded:
            ch_warnings.append(
                f"ALIGNMENT_DEGRADED_WARN: chapter {ch_id} lcs_match_ratio={ch_align.lcs_match_ratio:.4f}, "
                f"interpolated_ratio={ch_align.interpolated_ratio:.4f}."
            )

        ch_timeline = ChapterTimelineSchema(
            chapter_id=ch_id,
            fps=fps,
            chapter_audio_dur_ms=ch_align.chapter_audio_dur_ms,
            chapter_slot_dur_ms=ch_align.chapter_slot_dur_ms,
            breathing_tail_ms=ch_align.breathing_tail_ms,
            breathing_tail_frames=ch_align.breathing_tail_frames,
            lcs_match_ratio=round(ch_align.lcs_match_ratio, 6),
            interpolated_ratio=round(ch_align.interpolated_ratio, 6),
            alignment_degraded=ch_align.alignment_degraded,
            beats=[
                BeatTimelineSlotSchema(
                    beat_id=b.beat_id,
                    min_start_ms=b.min_start_ms,
                    max_end_ms=b.max_end_ms,
                    slot_start_ms=b.slot_start_ms,
                    slot_end_ms=b.slot_end_ms,
                    slot_dur_ms=b.slot_dur_ms,
                    start_frame=b.start_frame,
                    end_frame=b.end_frame,
                    frame_count=b.frame_count,
                    breathing_tail_ms=b.breathing_tail_ms,
                    breathing_tail_frames=b.breathing_tail_frames,
                    max_subtitle_lines=max_lines_by_beat.get(b.beat_id, 1),
                )
                for b in ch_align.beats
            ],
            aligned_spans=[
                AlignedSpanSchema(
                    span_id=sp.span_id,
                    beat_id=sp.beat_id,
                    display_text=sp.display_text,
                    align_ref_text=sp.align_ref_text,
                    start_ms=sp.start_ms,
                    end_ms=sp.end_ms,
                    token_count=sp.token_count,
                    interpolated_token_count=sp.interpolated_token_count,
                )
                for sp in ch_align.aligned_spans
            ],
            subtitles=cues,
            warnings=ch_warnings,
        )

        # Quality gates enforced BEFORE persisting chapter outputs or checkpoint
        ok, gate_err = _chapter_passes_quality_gates(
            ch_timeline, prod=prod, strict_align=strict_align
        )
        if not ok and gate_err is not None:
            raise TimelineStageError(gate_err[0], gate_err[1])

        atomic_write_text(
            subtitles_dir / f"{ch_id}.ass",
            build_chapter_ass(
                ch_timeline.subtitles,
                style,
                title=f"{script_artifact.job_id} - {ch_id}",
            ),
        )
        atomic_write_text(
            subtitles_dir / f"{ch_id}.srt",
            build_chapter_srt(ch_timeline.subtitles),
        )

        compiled_chapters.append(ch_timeline)
        checkpoint_entries[ch_id] = (cache_key, ch_timeline)
        _persist_checkpoint(
            checkpoint_path,
            project_dir=proj_dir,
            job_id=script_artifact.job_id,
            entries_by_id=checkpoint_entries,
        )

        if telemetry is not None:
            for w in ch_warnings:
                telemetry.record_warning(w)
            telemetry.record_event(
                "s5_chapter_aligned",
                {
                    "chapter_id": ch_id,
                    "provider": align_res.provider,
                    "lcs_match_ratio": ch_timeline.lcs_match_ratio,
                    "interpolated_ratio": ch_timeline.interpolated_ratio,
                    "cues": len(ch_timeline.subtitles),
                    "breathing_tail_ms": ch_timeline.breathing_tail_ms,
                },
            )

    is_dev_timeline = provider.name == "synthetic_dev" or any(
        "DEV_SYNTHETIC_ALIGNER_USED" in w for ch in compiled_chapters for w in ch.warnings
    )
    artifact = TimelineCompiledArtifact(
        job_id=script_artifact.job_id,
        fps=fps,
        aligner_backend=provider.name,
        dev_only=is_dev_timeline,
        chapters=compiled_chapters,
    )

    # Atomic write of full-video ASS/SRT and 05_timeline_compiled.json
    atomic_write_text(
        subtitles_dir / "full.ass",
        build_full_ass(artifact.chapters, style, title=script_artifact.job_id),
    )
    atomic_write_text(
        subtitles_dir / "full.srt",
        build_full_srt(artifact.chapters),
    )
    atomic_write_json(timeline_path, artifact.model_dump(mode="json"))
    # Keep incremental checkpoint on disk so post-completion single-chapter edits reuse unaffected chapters

    if telemetry is not None:
        elapsed_ms = int(round((time.monotonic() - t0) * 1000))
        telemetry.record_stage_timing("s5_timeline_compiler", elapsed_ms)

    return artifact


def compile_timeline_file(
    script_compiled_path: Path | str,
    *,
    voice_manifest_path: Optional[Path | str] = None,
    storyboard_compiled_path: Optional[Path | str] = None,
    use_storyboard: bool = True,
    subtitle_style_path: Optional[Path | str] = None,
    provider_name: Literal["qwen3_aligner", "synthetic_dev"] = "qwen3_aligner",
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_QWEN_ALIGNER_MODEL,
    language: str = "zh",
    fps: int = 30,
    max_cost_usd: Optional[float] = None,
    allow_local_http: bool = False,
    prod: bool = False,
    strict_align: bool = False,
    force: bool = False,
    out_dir: Optional[Path | str] = None,
    provider_override: Optional[AsrAlignerProvider] = None,
    cost_guard: Optional[CostGuard] = None,
    telemetry: Optional[TelemetryRecorder] = None,
) -> TimelineCompiledArtifact:
    """High-level entry point reading `02_script_compiled.json` + `04_voice_manifest.json` -> `05_timeline_compiled.json`."""
    script_p = Path(script_compiled_path)
    if not script_p.is_file():
        raise TimelineStageError("SCRIPT_COMPILED_MISSING", f"Compiled script not found: {script_p}")
    try:
        script_artifact = ScriptCompiledArtifact.model_validate(
            json.loads(script_p.read_text(encoding="utf-8"))
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        raise TimelineStageError(
            "SCRIPT_COMPILED_INVALID", f"Invalid 02_script_compiled.json: {exc}"
        ) from exc

    proj_dir = Path(out_dir) if out_dir is not None else script_p.parent

    voice_p = Path(voice_manifest_path) if voice_manifest_path is not None else (proj_dir / "04_voice_manifest.json")
    if not voice_p.is_file():
        raise TimelineStageError("VOICE_MANIFEST_MISSING", f"Voice manifest not found: {voice_p}")
    try:
        voice_manifest = VoiceManifestArtifact.model_validate(
            json.loads(voice_p.read_text(encoding="utf-8"))
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        raise TimelineStageError(
            "VOICE_MANIFEST_INVALID", f"Invalid 04_voice_manifest.json: {exc}"
        ) from exc

    storyboard_artifact: Optional[StoryboardCompiledArtifact] = None
    if use_storyboard:
        sb_p: Optional[Path] = None
        if storyboard_compiled_path is not None:
            sb_p = Path(storyboard_compiled_path)
            if not sb_p.is_file():
                raise TimelineStageError(
                    "STORYBOARD_COMPILED_MISSING", f"Storyboard not found: {sb_p}"
                )
        else:
            default_sb = proj_dir / "03_storyboard_compiled.json"
            if default_sb.is_file():
                sb_p = default_sb
        if sb_p is not None:
            try:
                storyboard_artifact = StoryboardCompiledArtifact.model_validate(
                    json.loads(sb_p.read_text(encoding="utf-8"))
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                raise TimelineStageError(
                    "STORYBOARD_COMPILED_INVALID", f"Invalid 03_storyboard_compiled.json: {exc}"
                ) from exc

    try:
        style = load_subtitle_style(subtitle_style_path)
    except Exception as exc:
        raise TimelineStageError(
            "SUBTITLE_STYLE_INVALID", f"Failed to load subtitle_style.json: {exc}"
        ) from exc

    active_cost_guard = cost_guard if cost_guard is not None else CostGuard(max_cost_usd=max_cost_usd)
    if provider_override is not None:
        provider = provider_override
    elif provider_name == "qwen3_aligner":
        provider = Qwen3ForcedAlignerAdapter(
            api_url=api_url,
            api_key=api_key,
            model=model,
            cost_guard=active_cost_guard,
            allow_local_http=allow_local_http,
        )
    elif provider_name == "synthetic_dev":
        provider = SyntheticDevAlignerAdapter()
    else:
        raise TimelineStageError(
            "ASR_PROVIDER_UNKNOWN", f"Unsupported ASR provider: {provider_name!r}"
        )

    return compile_timeline_stage(
        script_artifact,
        voice_manifest,
        project_dir=proj_dir,
        provider=provider,
        storyboard_artifact=storyboard_artifact,
        subtitle_style=style,
        fps=fps,
        language=language,
        prod=prod,
        strict_align=strict_align,
        force=force,
        telemetry=telemetry,
    )


def _cmd_align(args: argparse.Namespace) -> int:
    try:
        artifact = compile_timeline_file(
            args.script_compiled,
            voice_manifest_path=args.voice_manifest,
            storyboard_compiled_path=args.storyboard,
            use_storyboard=not args.no_storyboard,
            subtitle_style_path=args.subtitle_style,
            provider_name=args.provider,
            api_url=args.api_url,
            api_key=args.api_key,
            model=args.model,
            language=args.language,
            fps=args.fps,
            max_cost_usd=args.max_cost_usd,
            allow_local_http=args.allow_local_http,
            prod=args.prod,
            strict_align=args.strict_align,
            force=args.force,
            out_dir=args.out_dir,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(artifact.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        total_dur_ms = sum(ch.chapter_slot_dur_ms for ch in artifact.chapters)
        total_cues = sum(len(ch.subtitles) for ch in artifact.chapters)
        print(
            f"Stage 5 Align OK: job={artifact.job_id} fps={artifact.fps} "
            f"chapters={len(artifact.chapters)} total_slot_dur={total_dur_ms}ms cues={total_cues}"
        )
        for ch in artifact.chapters:
            for w in ch.warnings:
                print(f"  WARN [{ch.chapter_id}]: {w}")
    return 0


def add_align_subparser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "align",
        help="Stage 5: Forced alignment + span back-projection + SmartSub ASS/SRT + 05_timeline_compiled.json",
    )
    p.add_argument("script_compiled", type=str, help="Path to 02_script_compiled.json")
    p.add_argument(
        "--voice-manifest",
        type=str,
        default=None,
        help="Path to 04_voice_manifest.json (defaults to <project_dir>/04_voice_manifest.json)",
    )
    p.add_argument(
        "--storyboard",
        type=str,
        default=None,
        help="Optional path to 03_storyboard_compiled.json (for breathing tail)",
    )
    p.add_argument(
        "--no-storyboard",
        action="store_true",
        help="Ignore auto-detected 03_storyboard_compiled.json",
    )
    p.add_argument(
        "--subtitle-style",
        type=str,
        default=None,
        help="Optional custom subtitle_style.json path",
    )
    p.add_argument(
        "--provider",
        choices=["qwen3_aligner", "synthetic_dev"],
        default="qwen3_aligner",
        help="Forced-aligner provider (synthetic_dev is strictly dev-only)",
    )
    p.add_argument("--api-url", type=str, default=None, help="Qwen3-ForcedAligner HTTP endpoint URL")
    p.add_argument("--api-key", type=str, default=None, help="Optional Bearer token for aligner endpoint")
    p.add_argument(
        "--model",
        type=str,
        default=DEFAULT_QWEN_ALIGNER_MODEL,
        help="Aligner model identifier",
    )
    p.add_argument("--language", type=str, default="zh", help="Alignment language (default: zh)")
    p.add_argument("--fps", type=int, default=30, help="Target timeline FPS in [24, 60] (default: 30)")
    p.add_argument("--max-cost-usd", type=float, default=None, help="Hard ASR budget cap in USD")
    p.add_argument("--allow-local-http", action="store_true", help="Allow http://127.0.0.1 for local dev")
    p.add_argument("--prod", action="store_true", help="Production mode (blocks synthetic_dev & severe degradation)")
    p.add_argument(
        "--strict-align",
        action="store_true",
        help="Fail closed on alignment_degraded or zero-frame beats",
    )
    p.add_argument("--force", action="store_true", help="Bypass incremental checkpoint cache")
    p.add_argument("--out-dir", type=str, default=None, help="Output project directory")
    p.add_argument("--json", action="store_true", help="Output 05_timeline_compiled.json to stdout")
    p.set_defaults(func=_cmd_align)
