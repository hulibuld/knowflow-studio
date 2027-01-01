"""M2-2 Single Video/Audio Transcription & Structural Breakdown (`knowflow ref analyze-video <audio_or_mp4>`).

Workflow:
1. Validate local audio/video file (reject symlinks & unsupported extensions).
2. If video, extract mono 16 kHz audio track via FFmpeg (auto-compressing to 48 kbps MP3/M4A
   if raw PCM WAV would exceed the ASR upload size limit).
3. Transcribe with timestamps via explicit `asr_backend` (`openai_compat`, `qwen3_asr`, or
   dev-only `dev_stub`), enforcing `--max-cost-usd` (`CostGuard`) and `--prod` guard.
4. Emit `transcript.json`, `transcript.srt`, and structural breakdown `video_analysis.json`.
5. Optionally update `import_manifest.json` checkpoint status (`analyzed`).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.core.lock import JobLock, JobLockTimeoutError
from backend.core.storage import atomic_write_json, atomic_write_text
from backend.core.telemetry import CostGuard, TelemetryRecorder
from backend.providers.asr.transcribe import (
    DEFAULT_MAX_UPLOAD_MB,
    AsrError,
    AsrTranscriptionProvider,
    OpenAICompatAsrProvider,
    TranscriptResult,
    TranscriptSegment,
    _validate_no_control_chars,
    create_asr_transcriber,
)
from backend.ref.analyze_account import (
    RefAnalysisError,
    _effective_char_count,
    _sanitize_single_line,
    classify_opening_hook,
    count_data_citations,
    extract_transition_counts,
)
from backend.ref.manifest import (
    _UNSET,
    RefManifestError,
    _check_path_and_ancestors_not_symlink,
    classify_media_kind,
    load_import_manifest,
    mark_item_status,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_srt_timestamp(ms: int) -> str:
    """Format non-negative integer milliseconds as SRT timestamp `HH:MM:SS,mmm`."""
    if isinstance(ms, bool) or not isinstance(ms, int):
        raise TypeError(f"SRT timestamp ms must be an int (not bool), got {ms!r}")
    clamped = max(0, ms)
    hours = clamped // 3_600_000
    rem = clamped % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    seconds = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def render_transcript_srt(segments: List[TranscriptSegment]) -> str:
    """Render timestamped segments into standard SRT subtitle format."""
    blocks: List[str] = []
    cue_idx = 0
    for seg in sorted(segments, key=lambda s: (s.start_ms, s.end_ms)):
        clean_text = _sanitize_single_line(seg.text, max_len=500)
        if not clean_text:
            continue
        cue_idx += 1
        s_ms = max(0, seg.start_ms)
        e_ms = max(s_ms + 1, seg.end_ms)
        start_ts = format_srt_timestamp(s_ms)
        end_ts = format_srt_timestamp(e_ms)
        blocks.append(f"{cue_idx}\n{start_ts} --> {end_ts}\n{clean_text}\n")
    return "\n".join(blocks)


def extract_audio_track(
    video_path: Path,
    dest_dir: Path,
    *,
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB,
    timeout_s: int = 120,
) -> Path:
    """Extract mono 16 kHz audio track from a local video file using host FFmpeg.

    Produces PCM WAV when within upload budget; if WAV exceeds 90% of `max_upload_mb`,
    automatically transcodes to compact 48 kbps mono MP3 (or AAC M4A fallback).
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RefAnalysisError(
            "REF_FFMPEG_MISSING",
            "Host `ffmpeg` not found in PATH; required to extract audio track from video files.",
        )

    wav_out = dest_dir / f"{video_path.stem}_extracted.wav"
    cmd_wav = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path.resolve()),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_out),
    ]
    try:
        proc = subprocess.run(cmd_wav, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RefAnalysisError(
            "REF_AUDIO_EXTRACT_TIMEOUT",
            f"FFmpeg audio extraction timed out after {timeout_s}s for {video_path.name}.",
        ) from exc
    except OSError as exc:
        raise RefAnalysisError("REF_AUDIO_EXTRACT_FAILED", f"Failed to run FFmpeg: {exc}") from exc

    if proc.returncode != 0 or not wav_out.is_file() or wav_out.stat().st_size <= 44:
        err_msg = (proc.stderr or f"exit_code={proc.returncode}").strip()[:300]
        raise RefAnalysisError(
            "REF_AUDIO_EXTRACT_FAILED",
            f"FFmpeg failed to extract non-empty audio track from {video_path.name}: {err_msg}",
        )

    soft_limit = int(max(1.0, max_upload_mb) * 0.9 * 1024 * 1024)
    if wav_out.stat().st_size <= soft_limit:
        return wav_out

    # Long video: re-encode extracted WAV to compact 48 kbps mono MP3 (or AAC M4A fallback)
    for ext, codec in ((".mp3", "libmp3lame"), (".m4a", "aac")):
        comp_out = dest_dir / f"{video_path.stem}_extracted{ext}"
        cmd_comp = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav_out.resolve()),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            codec,
            "-b:a",
            "48k",
            str(comp_out),
        ]
        try:
            c_proc = subprocess.run(cmd_comp, capture_output=True, text=True, timeout=timeout_s, check=False)
        except Exception:
            continue
        if c_proc.returncode == 0 and comp_out.is_file() and comp_out.stat().st_size > 0:
            try:
                wav_out.unlink(missing_ok=True)
            except OSError:
                pass
            return comp_out

    return wav_out


def build_video_structural_breakdown(
    transcript: TranscriptResult,
    *,
    source_name: str,
    media_kind: str,
) -> Dict[str, Any]:
    """Build deterministic timestamped structural breakdown from ASR `TranscriptResult`."""
    segs = sorted(transcript.segments, key=lambda s: (s.start_ms, s.end_ms))
    full_text = transcript.text.strip() or " ".join(s.text for s in segs).strip()
    total_chars = _effective_char_count(full_text)
    if isinstance(transcript.duration_ms, bool) or not isinstance(transcript.duration_ms, int):
        raise TypeError(f'duration_ms must be int (not bool), got {type(transcript.duration_ms).__name__}')
    dur_ms = max(0, transcript.duration_ms)
    dur_s = dur_ms / 1000.0
    speaking_cps = round(total_chars / dur_s, 2) if dur_ms > 0 else 0.0
    if not segs and full_text:
        segs = [TranscriptSegment(start_ms=0, end_ms=max(1, dur_ms), text=full_text)]

    # Pause statistics across consecutive segments
    pauses_ms: List[int] = []
    for i in range(1, len(segs)):
        gap = segs[i].start_ms - segs[i - 1].end_ms
        if gap >= 500:
            pauses_ms.append(gap)

    # Opening hook window: seg 0 plus any following segments completing within first 15s
    hook_segs: List[TranscriptSegment] = []
    for idx, seg in enumerate(segs):
        if idx == 0 or seg.end_ms <= 15_000:
            hook_segs.append(seg)
        else:
            break
    hook_text = " ".join(s.text for s in hook_segs).strip() or full_text[:120]
    hook_style, hook_excerpt = classify_opening_hook(hook_text)
    hook_end_ms = hook_segs[-1].end_ms if hook_segs else min(15_000, dur_ms)

    # Group segments into structural sections (hook / body_XX / outro)
    sections_raw: List[Tuple[str, List[TranscriptSegment]]] = []
    if segs:
        if hook_segs:
            sections_raw.append(("hook", hook_segs))
        rem = segs[len(hook_segs):]
        cur_group: List[TranscriptSegment] = []
        for seg in rem:
            if not cur_group:
                cur_group.append(seg)
                continue
            gap = seg.start_ms - cur_group[-1].end_ms
            cur_span = cur_group[-1].end_ms - cur_group[0].start_ms
            if (cur_span >= 30_000) or (gap >= 1200 and cur_span >= 10_000):
                sections_raw.append(("body", cur_group))
                cur_group = [seg]
            else:
                cur_group.append(seg)
        if cur_group:
            sections_raw.append(("body", cur_group))

        # Promote final body group (or its closing segment) to `outro` when video >= 30s
        if dur_ms >= 30_000 and len(sections_raw) >= 2 and sections_raw[-1][0] == "body":
            last_grp = sections_raw[-1][1]
            if last_grp[0].start_ms >= int(dur_ms * 0.70):
                sections_raw[-1] = ("outro", last_grp)
            elif len(last_grp) >= 2 and last_grp[-1].start_ms >= int(dur_ms * 0.75):
                sections_raw[-1] = ("body", last_grp[:-1])
                sections_raw.append(("outro", [last_grp[-1]]))

    sections: List[Dict[str, Any]] = []
    body_idx = 0
    for role, group in sections_raw:
        if role == "body":
            body_idx += 1
            sec_id = f"body_{body_idx:02d}"
        else:
            sec_id = role
        s_ms = group[0].start_ms
        e_ms = max(s_ms + 1, max(g.end_ms for g in group))
        span_ms = e_ms - s_ms
        sec_text = " ".join(g.text for g in group).strip()
        sec_chars = _effective_char_count(sec_text)
        sec_cps = round(sec_chars / (span_ms / 1000.0), 2) if span_ms > 0 else 0.0
        sec_trans = [
            m for m, _ in sorted(extract_transition_counts(sec_text).items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        ]
        sections.append(
            {
                "section_id": sec_id,
                "role": role,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "duration_ms": span_ms,
                "segment_count": len(group),
                "char_count": sec_chars,
                "chars_per_sec": sec_cps,
                "data_points_count": count_data_citations(sec_text),
                "transition_markers": sec_trans,
                "text_excerpt": _sanitize_single_line(sec_text, max_len=160),
            }
        )

    total_citations = count_data_citations(full_text)
    citation_density = round((total_citations * 1000.0) / max(1, total_chars), 2)
    trans_counts: Counter[str] = extract_transition_counts(full_text)
    top_transitions = [
        {"marker": m, "count": c}
        for m, c in sorted(trans_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]

    return {
        "schema_version": "1.0",
        "generated_at": _utc_now_iso(),
        "source_file": source_name,
        "media_kind": media_kind,
        "asr_provider": transcript.provider,
        "asr_model": transcript.model,
        "language": transcript.language,
        "duration_ms": dur_ms,
        "segment_count": len(segs),
        "total_chars": total_chars,
        "speaking_rate_chars_per_sec": speaking_cps,
        "estimated_beat_count": max(1, int(round(dur_s / 4.5))),
        "opening_hook": {
            "hook_style": hook_style,
            "end_ms": hook_end_ms,
            "excerpt": hook_excerpt,
        },
        "data_citation_count": total_citations,
        "data_citation_density_per_1000_chars": citation_density,
        "top_transition_markers": top_transitions,
        "pause_stats": {
            "pause_count_ge_500ms": len(pauses_ms),
            "max_pause_ms": max(pauses_ms) if pauses_ms else 0,
            "avg_pause_ms": int(round(sum(pauses_ms) / len(pauses_ms))) if pauses_ms else 0,
        },
        "sections": sections,
        "cost_usd": float(transcript.cost_usd),
        "warnings": list(transcript.warnings),
    }


@dataclass(frozen=True)
class VideoAnalysisResult:
    """Structured result returned by `analyze_video_file`."""

    source_path: Path
    output_dir: Path
    transcript_json_path: Path
    transcript_srt_path: Path
    analysis_json_path: Path
    transcript: TranscriptResult
    analysis: Dict[str, Any]
    extracted_audio_path: Optional[Path] = None
    manifest_updated: bool = False
    warnings: List[str] = field(default_factory=list)


def _try_rel_posix(target: Path, root: Path) -> Optional[str]:
    try:
        rel = target.resolve().relative_to(root.resolve())
        return rel.as_posix()
    except ValueError:
        return None


def analyze_video_file(
    media_path: Path | str,
    *,
    output_dir: Optional[Path | str] = None,
    asr_backend: Optional[str] = None,
    asr_provider: Optional[AsrTranscriptionProvider] = None,
    language: str = "zh",
    prod: bool = False,
    max_cost_usd: Optional[float] = None,
    cost_guard: Optional[CostGuard] = None,
    telemetry: Optional[TelemetryRecorder] = None,
    keep_audio: bool = False,
    manifest_path: Optional[Path | str] = None,
    item_id: Optional[str] = None,
    lock_timeout: float = 10.0,
) -> VideoAnalysisResult:
    """Extract audio (if video), transcribe via `asr_backend`, and output structural breakdown."""
    src = Path(media_path)
    try:
        _check_path_and_ancestors_not_symlink(src, label="media_path")
    except RefManifestError as exc:
        raise RefAnalysisError(exc.code, exc.message) from exc
    if not src.is_file():
        raise RefAnalysisError("REF_MEDIA_NOT_FOUND", f"Media file not found: {src}")
    if src.stat().st_size <= 0:
        raise RefAnalysisError("REF_MEDIA_EMPTY", f"Media file is empty: {src.name}")

    kind = classify_media_kind(src)
    if kind not in ("audio", "video"):
        raise RefAnalysisError(
            "REF_UNSUPPORTED_MEDIA",
            f"Unsupported media file {src.name!r}; expected audio or video file.",
        )

    out_root = Path(output_dir) if output_dir is not None else (src.parent / f"{src.stem}_analysis")
    try:
        _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
        out_root.mkdir(parents=True, exist_ok=True)
        _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
    except RefManifestError as exc:
        raise RefAnalysisError(exc.code, exc.message) from exc
    except OSError as exc:
        raise RefAnalysisError("REF_OUTPUT_IO_ERROR", f"Cannot prepare output_dir {out_root}: {exc}") from exc

    t_json_path = out_root / "transcript.json"
    t_srt_path = out_root / "transcript.srt"
    a_json_path = out_root / "video_analysis.json"
    lock_path = out_root / ".knowflow_ref.lock"
    try:
        _check_path_and_ancestors_not_symlink(lock_path, label=".knowflow_ref.lock")
        for out_p in (t_json_path, t_srt_path, a_json_path):
            _check_path_and_ancestors_not_symlink(out_p, label=out_p.name)
            if out_p.exists() and out_p.is_dir():
                raise RefAnalysisError(
                    "REF_INVALID_OUTPUT_PATH",
                    f"Cannot overwrite existing directory as output file: {out_p}",
                )
    except RefManifestError as exc:
        raise RefAnalysisError(exc.code, exc.message) from exc

    # Fail-fast manifest & explicit item_id validation BEFORE any FFmpeg/paid ASR work
    if manifest_path is not None:
        mp_pre = Path(manifest_path)
        pre_manifest = load_import_manifest(mp_pre)
        if item_id is not None and not any(it.item_id == item_id for it in pre_manifest.items):
            raise RefManifestError(
                "REF_ITEM_NOT_FOUND",
                f"Item ID {item_id!r} not found in manifest {mp_pre}",
            )

    guard = cost_guard
    if guard is None and max_cost_usd is not None:
        guard = CostGuard(max_cost_usd=max_cost_usd)

    provider = asr_provider or create_asr_transcriber(asr_backend)
    max_mb = float(getattr(provider, "max_upload_mb", DEFAULT_MAX_UPLOAD_MB))

    # Fail-fast provider/prod/credential/language checks BEFORE any FFmpeg extraction or output writes
    if language is not None:
        _validate_no_control_chars(language, field_name="language", allow_empty=False)
    if prod and getattr(provider, "dev_only", False):
        raise AsrError(
            "DEV_ASR_FORBIDDEN_IN_PROD",
            "DevStubAsrProvider is strictly forbidden when --prod is enabled. "
            "Set --asr-backend openai_compat or --asr-backend qwen3_asr.",
        )
    if isinstance(provider, OpenAICompatAsrProvider) and not provider.api_key and not provider.allow_local_http:
        raise AsrError(
            "ASR_API_KEY_MISSING",
            "OpenAICompatAsrProvider requires an API key (OPENAI_API_KEY or KNOWFLOW_ASR_API_KEY) "
            "for non-local endpoints.",
        )
    if kind == "video" and keep_audio:
        try:
            for cand_ext in (".wav", ".mp3", ".m4a"):
                cand_audio = out_root / f"{src.stem}_extracted{cand_ext}"
                _check_path_and_ancestors_not_symlink(cand_audio, label="extracted_audio")
                if cand_audio.exists() and cand_audio.is_dir():
                    raise RefAnalysisError(
                        "REF_INVALID_OUTPUT_PATH",
                        f"Cannot save extracted audio over existing directory: {cand_audio}",
                    )
        except RefManifestError as exc:
            raise RefAnalysisError(exc.code, exc.message) from exc

    saved_audio_path: Optional[Path] = None
    with tempfile.TemporaryDirectory(prefix="knowflow_ref_audio_") as tmpdir:
        if kind == "video":
            audio_for_asr = extract_audio_track(src, Path(tmpdir), max_upload_mb=max_mb)
        else:
            audio_for_asr = src

        transcript = provider.transcribe(
            audio_for_asr,
            language=language,
            prod=prod,
            cost_guard=guard,
            telemetry=telemetry,
        )

        analysis = build_video_structural_breakdown(
            transcript,
            source_name=src.name,
            media_kind=kind,
        )

        transcript_payload: Dict[str, Any] = {
            "schema_version": "1.0",
            "generated_at": _utc_now_iso(),
            "source_file": src.name,
            "provider": transcript.provider,
            "model": transcript.model,
            "language": transcript.language,
            "duration_ms": transcript.duration_ms,
            "cost_usd": float(transcript.cost_usd),
            "text": transcript.text,
            "segments": [
                {"start_ms": s.start_ms, "end_ms": s.end_ms, "text": s.text}
                for s in transcript.segments
            ],
            "warnings": list(transcript.warnings),
        }
        srt_text = render_transcript_srt(transcript.segments)

        try:
            _check_path_and_ancestors_not_symlink(lock_path, label=".knowflow_ref.lock")
        except RefManifestError as exc:
            raise RefAnalysisError(exc.code, exc.message) from exc
        lock = JobLock(lock_path, timeout=lock_timeout)
        try:
            with lock:
                for out_p in (t_json_path, t_srt_path, a_json_path):
                    _check_path_and_ancestors_not_symlink(out_p, label=out_p.name)
                    if out_p.exists() and out_p.is_dir():
                        raise RefAnalysisError(
                            "REF_INVALID_OUTPUT_PATH",
                            f"Cannot overwrite existing directory as output file: {out_p}",
                        )
                if kind == "video" and keep_audio:
                    dest_audio = out_root / audio_for_asr.name
                    _check_path_and_ancestors_not_symlink(dest_audio, label="extracted_audio")
                    if dest_audio.exists() and dest_audio.is_dir():
                        raise RefAnalysisError(
                            "REF_INVALID_OUTPUT_PATH",
                            f"Cannot save extracted audio over existing directory: {dest_audio}",
                        )
                    tmp_copy: Optional[Path] = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            dir=str(out_root),
                            prefix=f".{dest_audio.name}.",
                            suffix=".tmp",
                            delete=False,
                        ) as tf:
                            tmp_copy = Path(tf.name)
                            with audio_for_asr.open("rb") as src_f:
                                shutil.copyfileobj(src_f, tf)
                        tmp_copy.replace(dest_audio)
                        tmp_copy = None
                    finally:
                        if tmp_copy is not None:
                            try:
                                tmp_copy.unlink(missing_ok=True)
                            except OSError:
                                pass
                    saved_audio_path = dest_audio
                atomic_write_json(t_json_path, transcript_payload)
                atomic_write_text(t_srt_path, srt_text)
                atomic_write_json(a_json_path, analysis)
        except RefManifestError as exc:
            raise RefAnalysisError(exc.code, exc.message) from exc
        except JobLockTimeoutError as exc:
            raise RefAnalysisError("REF_LOCK_TIMEOUT", str(exc)) from exc

    manifest_updated = False
    warnings = list(transcript.warnings)
    if manifest_path is not None:
        mp = Path(manifest_path)
        manifest = load_import_manifest(mp)
        target_id = item_id
        if target_id is None:
            rel_src = _try_rel_posix(src, mp.parent)
            if rel_src is not None:
                for it in manifest.items:
                    if it.rel_path == rel_src:
                        target_id = it.item_id
                        break
        if target_id is not None:
            rel_t = _try_rel_posix(t_json_path, mp.parent)
            rel_a = _try_rel_posix(a_json_path, mp.parent)
            if rel_t is None or rel_a is None:
                warnings.append(
                    f"REF_MANIFEST_ARTIFACT_OUTSIDE_ROOT: output_dir ({out_root.name}) is outside "
                    f"manifest root ({mp.parent.name}); artifact paths were not stored in manifest."
                )
            mark_item_status(
                mp,
                target_id,
                status="analyzed",
                transcript_path=rel_t if rel_t is not None else _UNSET,
                analysis_path=rel_a if rel_a is not None else _UNSET,
                duration_ms=transcript.duration_ms,
                lock_timeout=lock_timeout,
            )
            manifest_updated = True
        else:
            warnings.append(
                f"REF_MANIFEST_ITEM_UNMATCHED: could not match {src.name} in {mp.name}; pass --item-id explicitly."
            )

    if telemetry is not None:
        telemetry.record_event(
            "ref_analyze_video",
            {
                "source_file": src.name,
                "media_kind": kind,
                "provider": transcript.provider,
                "duration_ms": transcript.duration_ms,
                "section_count": len(analysis["sections"]),
                "cost_usd": float(transcript.cost_usd),
            },
        )

    return VideoAnalysisResult(
        source_path=src,
        output_dir=out_root,
        transcript_json_path=t_json_path,
        transcript_srt_path=t_srt_path,
        analysis_json_path=a_json_path,
        transcript=transcript,
        analysis=analysis,
        extracted_audio_path=saved_audio_path,
        manifest_updated=manifest_updated,
        warnings=warnings,
    )
