"""Stage 6a: Deterministic 5+1 primitive scene render, check_frames QA, Auto-Repair & `06_render_manifest.json`."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import ValidationError

from backend.core.storage import (
    atomic_write_json,
    atomic_write_text,
    canonical_json_hash,
    sha256_file,
)
from backend.core.telemetry import TelemetryRecorder
from backend.render import (
    BeatRenderPlan,
    PlaywrightCdpRenderBackend,
    RenderBackend,
    RenderError,
    RenderLayoutError,
    StubDevRenderBackend,
    compute_scaled_ai_badge_box,
    compute_scaled_canvas,
    compute_scaled_safe_zone_height_px,
)
from backend.schemas.common import ALLOWED_PROD_LICENSES
from backend.schemas.render import (
    BeatRenderRecordSchema,
    ChapterRenderArtifactSchema,
    FrameLayoutCheckSchema,
    RenderManifestArtifact,
)
from backend.schemas.storyboard import (
    BeatStoryboardSchema,
    ChapterStoryboardSchema,
    DataChartPayload,
    MediaStagePayload,
    StoryboardCompiledArtifact,
)
from backend.schemas.subtitle_style import SubtitleStyleConfig, load_subtitle_style
from backend.schemas.timeline import ChapterTimelineSchema, TimelineCompiledArtifact
from backend.templates import get_primitive_check_frames, render_beat_scene_html

RENDER_CHECKPOINT_REL = "renders/.render_checkpoint.json"
MAX_MEDIA_ASSET_BYTES = 20 * 1024 * 1024  # 20 MiB
MAX_LAYOUT_REPAIR_RETRIES = 2

_ALLOWED_MEDIA_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

BeatLayoutRepairFn = Callable[
    [str, str, Sequence[FrameLayoutCheckSchema], int],
    Optional[Dict[str, Any]],
]
Stage3RecompileFn = Callable[[Path], StoryboardCompiledArtifact]


class RenderStageError(RuntimeError):
    """Structured Stage 6a render stage error."""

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
        raise RenderStageError(error_code, f"{label} escapes project_dir: {target_path}") from exc

    if any(part == ".." for part in rel.parts):
        raise RenderStageError(error_code, f"{label} contains '..' traversal: {rel.as_posix()}")

    cur = project_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise RenderStageError(
                error_code,
                f"Refusing to access {label} through symlink: {rel.as_posix()}",
            )

    resolved = target_path.resolve()
    if resolved != proj_resolved and proj_resolved not in resolved.parents:
        raise RenderStageError(
            error_code,
            f"{label} resolves outside project_dir: {rel.as_posix()}",
        )
    return resolved


def _load_asset_manifest(project_dir: Path, *, prod: bool = False) -> Dict[str, Dict[str, Any]]:
    manifest_p = project_dir / "asset_manifest.json"
    if manifest_p.is_symlink():
        if prod:
            raise RenderStageError(
                "RENDER_MEDIA_MANIFEST_INVALID",
                "Refusing to read symlinked asset_manifest.json under --prod.",
            )
        return {}
    if not manifest_p.exists():
        return {}
    if not manifest_p.is_file():
        if prod:
            raise RenderStageError(
                "RENDER_MEDIA_MANIFEST_INVALID",
                "asset_manifest.json is not a regular file under --prod.",
            )
        return {}
    try:
        raw = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        if prod:
            raise RenderStageError(
                "RENDER_MEDIA_MANIFEST_INVALID",
                f"asset_manifest.json is corrupt or unreadable under --prod: {exc}",
            ) from exc
        return {}
    if not isinstance(raw, dict):
        if prod:
            raise RenderStageError(
                "RENDER_MEDIA_MANIFEST_INVALID",
                "asset_manifest.json root must be a JSON object under --prod.",
            )
        return {}
    items = raw.get("assets")
    if not isinstance(items, list):
        if prod:
            raise RenderStageError(
                "RENDER_MEDIA_MANIFEST_INVALID",
                "asset_manifest.json 'assets' must be a JSON list under --prod.",
            )
        return {}
    result: Dict[str, Dict[str, Any]] = {}
    for idx, it in enumerate(items):
        if not isinstance(it, dict) or not isinstance(it.get("asset_id"), str) or not it["asset_id"].strip():
            if prod:
                raise RenderStageError(
                    "RENDER_MEDIA_MANIFEST_INVALID",
                    f"asset_manifest.json assets[{idx}] must be an object with non-empty string asset_id under --prod.",
                )
            continue
        aid = it["asset_id"].strip()
        if prod and aid in result:
            raise RenderStageError(
                "RENDER_MEDIA_MANIFEST_INVALID",
                f"Duplicate asset_id {aid!r} in asset_manifest.json under --prod.",
            )
        result[aid] = it
    return result


def _resolve_media_asset(
    asset_id: str,
    *,
    project_dir: Path,
    asset_manifest: Dict[str, Dict[str, Any]],
    prod: bool,
) -> Tuple[Path, str, str]:
    """Validate local media asset containment, license in --prod, MIME type, size cap -> (path, sha256, data_uri)."""
    raw_id = (asset_id or "").strip()
    if not raw_id or "://" in raw_id or Path(raw_id).is_absolute():
        raise RenderStageError(
            "RENDER_MEDIA_ASSET_INVALID",
            f"media_stage asset_id must be a relative local project path/id, got {raw_id!r}",
        )

    rel_str = raw_id
    entry = asset_manifest.get(raw_id)
    if entry is None:
        if prod:
            raise RenderStageError(
                "RENDER_MEDIA_LICENSE_BLOCKED",
                f"media_stage asset {raw_id!r} is missing from asset_manifest.json under --prod.",
            )
    else:
        lic = str(entry.get("license") or "").strip().lower()
        if prod and lic not in ALLOWED_PROD_LICENSES:
            raise RenderStageError(
                "RENDER_MEDIA_LICENSE_BLOCKED",
                f"media_stage asset {raw_id!r} has disallowed license {lic!r} under --prod (allowed: {sorted(ALLOWED_PROD_LICENSES)}).",
            )
        has_path_key = ("path" in entry) or ("local_path" in entry)
        raw_path = entry.get("path") if "path" in entry else entry.get("local_path")
        if has_path_key and (not isinstance(raw_path, str) or not raw_path.strip()):
            if prod:
                raise RenderStageError(
                    "RENDER_MEDIA_MANIFEST_INVALID",
                    f"media_stage asset {raw_id!r} has empty/invalid path in asset_manifest.json under --prod.",
                )
        elif isinstance(raw_path, str) and raw_path.strip():
            rel_str = raw_path.strip()
            if "://" in rel_str or Path(rel_str).is_absolute():
                raise RenderStageError(
                    "RENDER_MEDIA_ASSET_INVALID",
                    f"asset_manifest path for {raw_id!r} must be relative, got {rel_str!r}",
                )

    rel_path = Path(rel_str)
    if not rel_path.parts or rel_path.parts[0] != "assets":
        rel_path = Path("assets") / rel_path

    candidate = project_dir / rel_path
    resolved = _check_safe_project_path(
        candidate,
        project_dir=project_dir,
        error_code="RENDER_MEDIA_SYMLINK_ESCAPE",
        label=f"media asset {rel_path.as_posix()}",
    )
    if not resolved.is_file():
        raise RenderStageError(
            "RENDER_MEDIA_ASSET_MISSING",
            f"media_stage asset file not found: {rel_path.as_posix()}",
        )
    ext = resolved.suffix.lower()
    mime = _ALLOWED_MEDIA_MIME.get(ext)
    if mime is None:
        raise RenderStageError(
            "RENDER_MEDIA_UNSUPPORTED_TYPE",
            f"Unsupported media asset extension {ext!r} for {rel_path.as_posix()}",
        )
    size = resolved.stat().st_size
    if size <= 0:
        raise RenderStageError("RENDER_MEDIA_ASSET_EMPTY", f"Media asset is empty: {rel_path.as_posix()}")
    if size > MAX_MEDIA_ASSET_BYTES:
        raise RenderStageError(
            "RENDER_MEDIA_ASSET_TOO_LARGE",
            f"Media asset {rel_path.as_posix()} exceeds {MAX_MEDIA_ASSET_BYTES} bytes cap.",
        )

    asset_sha = sha256_file(resolved)
    if entry is not None:
        expected_sha = str(entry.get("sha256") or "").strip().lower()
        if prod and not expected_sha:
            raise RenderStageError(
                "RENDER_MEDIA_SHA256_MISSING",
                f"media_stage asset {raw_id!r} is missing required sha256 in asset_manifest.json under --prod.",
            )
        if expected_sha and asset_sha.lower() != expected_sha:
            raise RenderStageError(
                "RENDER_MEDIA_SHA256_MISMATCH",
                f"media_stage asset {raw_id!r} sha256 mismatch: expected={expected_sha}, actual={asset_sha}.",
            )
    b64 = base64.b64encode(resolved.read_bytes()).decode("ascii")
    return resolved, asset_sha, f"data:{mime};base64,{b64}"


def _compute_chapter_render_cache_key(
    *,
    sb_ch: ChapterStoryboardSchema,
    tl_ch: ChapterTimelineSchema,
    backend_name: str,
    width: int,
    height: int,
    scale: float,
    ai_label_enabled: bool,
    style_sha256: str,
    media_shas: Dict[str, str],
) -> str:
    beat_sig = [
        [b.beat_id, b.start_frame, b.end_frame, b.frame_count, b.breathing_tail_frames, b.max_subtitle_lines]
        for b in tl_ch.beats
    ]
    return canonical_json_hash(
        {
            "chapter_id": sb_ch.chapter_id,
            "visual_hash": sb_ch.visual_hash,
            "theme_id": sb_ch.theme_id,
            "backend": backend_name,
            "fps": tl_ch.fps,
            "width": width,
            "height": height,
            "scale": round(float(scale), 4),
            "ai_label_enabled": bool(ai_label_enabled),
            "style_sha256": style_sha256,
            "chapter_slot_dur_ms": tl_ch.chapter_slot_dur_ms,
            "beats": beat_sig,
            "media_shas": dict(sorted(media_shas.items())),
        }
    )


def _load_render_checkpoint(
    checkpoint_path: Path,
    *,
    project_dir: Path,
    expected_job_id: str,
) -> Dict[str, Tuple[str, ChapterRenderArtifactSchema]]:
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
    if not isinstance(raw, dict) or raw.get("job_id") != expected_job_id:
        return {}
    raw_chapters = raw.get("chapters")
    if not isinstance(raw_chapters, dict):
        return {}
    loaded: Dict[str, Tuple[str, ChapterRenderArtifactSchema]] = {}
    for ch_id, entry in raw_chapters.items():
        if not isinstance(ch_id, str) or not isinstance(entry, dict):
            continue
        cache_key = entry.get("cache_key")
        artifact_raw = entry.get("artifact")
        if not isinstance(cache_key, str) or not isinstance(artifact_raw, dict):
            continue
        try:
            parsed = ChapterRenderArtifactSchema.model_validate(artifact_raw)
            if parsed.chapter_id == ch_id:
                loaded[ch_id] = (cache_key, parsed)
        except Exception:
            continue
    return loaded


def _persist_render_checkpoint(
    checkpoint_path: Path,
    *,
    project_dir: Path,
    job_id: str,
    entries_by_id: Dict[str, Tuple[str, ChapterRenderArtifactSchema]],
) -> None:
    _check_safe_project_path(
        checkpoint_path,
        project_dir=project_dir,
        error_code="RENDER_CHECKPOINT_SYMLINK",
        label="render checkpoint",
    )
    payload = {
        "schema_version": "1.0",
        "job_id": job_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "chapters": {
            ch_id: {
                "cache_key": cache_key,
                "artifact": ch_art.model_dump(mode="json"),
            }
            for ch_id, (cache_key, ch_art) in entries_by_id.items()
        },
    }
    atomic_write_json(checkpoint_path, payload)


def _patch_beat_in_storyboard_yaml(
    storyboard_yaml_path: Path,
    *,
    chapter_id: str,
    beat_id: str,
    patched_beat: Dict[str, Any],
    target_path: Optional[Path] = None,
) -> None:
    """Apply a comment-preserving single-Beat patch to `03_storyboard.yaml` using `ruamel.yaml`."""
    from ruamel.yaml import YAML

    yaml = YAML()
    yaml.preserve_quotes = True
    data = yaml.load(storyboard_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("chapters"), list):
        raise RenderStageError(
            "RENDER_REPAIR_YAML_INVALID",
            f"Cannot locate chapters list in {storyboard_yaml_path.name} for Auto-Repair.",
        )

    patched = False
    for ch in data["chapters"]:
        if isinstance(ch, dict) and ch.get("chapter_id") == chapter_id:
            beats = ch.get("beats")
            if isinstance(beats, list):
                for idx, b in enumerate(beats):
                    if isinstance(b, dict) and b.get("beat_id") == beat_id:
                        for k, v in patched_beat.items():
                            b[k] = v
                        beats[idx] = b
                        patched = True
                        break
        if patched:
            break

    if not patched:
        raise RenderStageError(
            "RENDER_REPAIR_BEAT_NOT_FOUND",
            f"Beat ({chapter_id}, {beat_id}) not found in {storyboard_yaml_path.name}.",
        )

    from io import StringIO

    buf = StringIO()
    yaml.dump(data, buf)
    atomic_write_text(target_path or storyboard_yaml_path, buf.getvalue())


def _build_chapter_beat_plans(
    *,
    sb_ch: ChapterStoryboardSchema,
    tl_ch: ChapterTimelineSchema,
    style: SubtitleStyleConfig,
    width: int,
    height: int,
    scale: float,
    ai_label_enabled: bool,
    ai_badge_box_px: Optional[Dict[str, int]],
    media_data_uris: Dict[str, str],
    write_scene_html: bool,
    scenes_dir: Path,
) -> List[BeatRenderPlan]:
    sb_by_beat: Dict[str, BeatStoryboardSchema] = {b.beat_id: b for b in sb_ch.beats}
    plans: List[BeatRenderPlan] = []
    for tl_beat in tl_ch.beats:
        sb_beat = sb_by_beat[tl_beat.beat_id]
        safe_h = compute_scaled_safe_zone_height_px(style, tl_beat.max_subtitle_lines, scale)
        check_frames = get_primitive_check_frames(sb_beat.payload.primitive, tl_beat.frame_count)
        asset_uri: Optional[str] = None
        if isinstance(sb_beat.payload, MediaStagePayload):
            asset_uri = media_data_uris.get(sb_beat.payload.asset_id)

        scene_html = render_beat_scene_html(
            sb_beat.payload,
            theme_id=sb_ch.theme_id,
            font_family=style.font_family,
            canvas_width=width,
            canvas_height=height,
            safe_zone_bottom_px=safe_h,
            ai_label_enabled=ai_label_enabled,
            ai_badge_text=style.ai_badge.text,
            ai_badge_box_px=ai_badge_box_px,
            frame_count=max(1, tl_beat.frame_count),
            fps=tl_ch.fps,
            breathing_tail_frames=tl_beat.breathing_tail_frames,
            asset_data_uri=asset_uri,
            fonts_dir=style.fontsdir,
        )
        scene_rel: Optional[str] = None
        if write_scene_html:
            scene_rel = f"renders/scenes/{sb_ch.chapter_id}_{tl_beat.beat_id}.html"
            atomic_write_text(scenes_dir / f"{sb_ch.chapter_id}_{tl_beat.beat_id}.html", scene_html)

        is_illustrative = isinstance(sb_beat.payload, DataChartPayload) and bool(
            sb_beat.payload.is_illustrative
        )
        plans.append(
            BeatRenderPlan(
                chapter_id=sb_ch.chapter_id,
                beat_id=tl_beat.beat_id,
                beat_storyboard=sb_beat,
                start_frame=tl_beat.start_frame,
                end_frame=tl_beat.end_frame,
                frame_count=tl_beat.frame_count,
                max_subtitle_lines=tl_beat.max_subtitle_lines,
                safe_zone_bottom_px=safe_h,
                check_frames=check_frames,
                scene_html=scene_html,
                scene_html_rel=scene_rel,
                illustrative_badge_rendered=is_illustrative,
                breathing_tail_frames=tl_beat.breathing_tail_frames,
            )
        )
    return plans


def compile_render_stage(
    storyboard_artifact: StoryboardCompiledArtifact,
    timeline_artifact: TimelineCompiledArtifact,
    *,
    project_dir: Path,
    backend: RenderBackend,
    subtitle_style: Optional[SubtitleStyleConfig] = None,
    scale: float = 1.0,
    ai_label_enabled: bool = True,
    prod: bool = False,
    allow_degraded: bool = False,
    force: bool = False,
    write_scene_html: bool = True,
    storyboard_yaml_path: Optional[Path] = None,
    layout_repair_fn: Optional[BeatLayoutRepairFn] = None,
    stage3_recompile_fn: Optional[Stage3RecompileFn] = None,
    max_repair_retries: int = MAX_LAYOUT_REPAIR_RETRIES,
    telemetry: Optional[TelemetryRecorder] = None,
) -> RenderManifestArtifact:
    """Execute Stage 6a chapter rendering with multi-point check_frames QA & Auto-Repair."""
    t0 = time.monotonic()
    proj_dir = Path(project_dir)

    # --- 1. Zero-side-effect preflight BEFORE creating renders/ ---
    style = subtitle_style if subtitle_style is not None else load_subtitle_style()
    try:
        width, height = compute_scaled_canvas(style, scale)
    except ValueError as exc:
        raise RenderStageError("RENDER_INVALID_SCALE", str(exc)) from exc

    if isinstance(max_repair_retries, bool) or not isinstance(max_repair_retries, int) or max_repair_retries < 0:
        raise RenderStageError(
            "RENDER_INVALID_RETRIES",
            f"max_repair_retries must be int >= 0, got {max_repair_retries!r}",
        )
    repair_cap = min(max_repair_retries, MAX_LAYOUT_REPAIR_RETRIES)

    if prod and backend.name == "stub_dev":
        raise RenderError(
            "STUB_RENDERER_FORBIDDEN_IN_PROD",
            "StubDevRenderBackend is strictly dev-only and forbidden when --prod is enabled.",
        )

    if prod and not ai_label_enabled:
        raise RenderStageError(
            "AI_LABEL_REQUIRED_IN_PROD",
            "Visible AI disclosure badge (ai_label_enabled=True) is mandatory when --prod is enabled.",
        )

    if prod and (
        timeline_artifact.dev_only
        or (timeline_artifact.aligner_backend or "").strip().lower() == "synthetic_dev"
        or any(
            "DEV_SYNTHETIC_ALIGNER_USED" in w
            for ch in timeline_artifact.chapters
            for w in ch.warnings
        )
    ):
        raise RenderStageError(
            "SYNTHETIC_TIMELINE_FORBIDDEN_IN_PROD",
            "Timeline generated by dev-only SyntheticDevAlignerAdapter is forbidden when --prod is enabled.",
        )

    if storyboard_artifact.job_id != timeline_artifact.job_id:
        raise RenderStageError(
            "RENDER_JOB_ID_MISMATCH",
            f"job_id mismatch between storyboard ({storyboard_artifact.job_id!r}) and timeline ({timeline_artifact.job_id!r}).",
        )

    sb_ch_ids = [c.chapter_id for c in storyboard_artifact.chapters]
    tl_ch_ids = [c.chapter_id for c in timeline_artifact.chapters]
    if sb_ch_ids != tl_ch_ids:
        raise RenderStageError(
            "RENDER_CHAPTER_MISMATCH",
            f"Chapter list mismatch between storyboard {sb_ch_ids} and timeline {tl_ch_ids}.",
        )

    sb_by_id: Dict[str, ChapterStoryboardSchema] = {c.chapter_id: c for c in storyboard_artifact.chapters}
    tl_by_id: Dict[str, ChapterTimelineSchema] = {c.chapter_id: c for c in timeline_artifact.chapters}

    for ch_id in sb_ch_ids:
        sb_ch = sb_by_id[ch_id]
        tl_ch = tl_by_id[ch_id]
        if tl_ch.alignment_degraded and not allow_degraded:
            raise RenderStageError(
                "RENDER_ALIGNMENT_DEGRADED_BLOCKED",
                f"Chapter {ch_id} has alignment_degraded=True; re-align chapter or pass --allow-degraded.",
            )
        sb_beats = [b.beat_id for b in sb_ch.beats]
        tl_beats = [b.beat_id for b in tl_ch.beats]
        if sb_beats != tl_beats:
            raise RenderStageError(
                "RENDER_BEAT_MISMATCH",
                f"Chapter {ch_id} beat list mismatch between storyboard {sb_beats} and timeline {tl_beats}.",
            )

    # Validate all media_stage assets up front (containment, non-symlink, license in --prod, MIME, size)
    asset_manifest = _load_asset_manifest(proj_dir, prod=prod)
    media_shas_by_ch: Dict[str, Dict[str, str]] = {}
    media_uris_by_ch: Dict[str, Dict[str, str]] = {}
    for ch_id in sb_ch_ids:
        ch_shas: Dict[str, str] = {}
        ch_uris: Dict[str, str] = {}
        for b in sb_by_id[ch_id].beats:
            if isinstance(b.payload, MediaStagePayload):
                _, sha_val, uri_val = _resolve_media_asset(
                    b.payload.asset_id,
                    project_dir=proj_dir,
                    asset_manifest=asset_manifest,
                    prod=prod,
                )
                ch_shas[b.payload.asset_id] = sha_val
                ch_uris[b.payload.asset_id] = uri_val
        media_shas_by_ch[ch_id] = ch_shas
        media_uris_by_ch[ch_id] = ch_uris

    # Validate output directory & file targets are symlink-safe BEFORE creating directories
    renders_dir = proj_dir / "renders"
    scenes_dir = renders_dir / "scenes"
    manifest_path = proj_dir / "06_render_manifest.json"
    checkpoint_path = proj_dir / RENDER_CHECKPOINT_REL
    for path_obj, code, label in (
        (renders_dir, "RENDER_DIR_SYMLINK_ESCAPE", "renders directory"),
        (scenes_dir, "RENDER_DIR_SYMLINK_ESCAPE", "renders/scenes directory"),
        (manifest_path, "RENDER_MANIFEST_SYMLINK_ESCAPE", "06_render_manifest.json"),
        (checkpoint_path, "RENDER_CHECKPOINT_SYMLINK", "render checkpoint"),
    ):
        _check_safe_project_path(path_obj, project_dir=proj_dir, error_code=code, label=label)

    for ch_id in sb_ch_ids:
        _check_safe_project_path(
            renders_dir / f"{ch_id}.mp4",
            project_dir=proj_dir,
            error_code="RENDER_VIDEO_SYMLINK_ESCAPE",
            label=f"renders/{ch_id}.mp4",
        )
        if write_scene_html:
            for b in sb_by_id[ch_id].beats:
                _check_safe_project_path(
                    scenes_dir / f"{ch_id}_{b.beat_id}.html",
                    project_dir=proj_dir,
                    error_code="RENDER_SCENE_SYMLINK_ESCAPE",
                    label=f"renders/scenes/{ch_id}_{b.beat_id}.html",
                )

    if storyboard_yaml_path is not None:
        _check_safe_project_path(
            Path(storyboard_yaml_path),
            project_dir=proj_dir,
            error_code="RENDER_STORYBOARD_SYMLINK_ESCAPE",
            label="03_storyboard.yaml",
        )

    # --- 2. Preflight passed; prepare output dirs & preload still-valid checkpoints ---
    proj_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)
    if write_scene_html:
        scenes_dir.mkdir(parents=True, exist_ok=True)

    style_sha256 = canonical_json_hash(style.model_dump(mode="json"))
    ai_badge_box_px = compute_scaled_ai_badge_box(style, scale) if ai_label_enabled else {}

    existing_cp = (
        {}
        if force
        else _load_render_checkpoint(
            checkpoint_path, project_dir=proj_dir, expected_job_id=storyboard_artifact.job_id
        )
    )

    expected_cache_keys: Dict[str, str] = {}
    for ch_id in sb_ch_ids:
        expected_cache_keys[ch_id] = _compute_chapter_render_cache_key(
            sb_ch=sb_by_id[ch_id],
            tl_ch=tl_by_id[ch_id],
            backend_name=backend.name,
            width=width,
            height=height,
            scale=scale,
            ai_label_enabled=ai_label_enabled,
            style_sha256=style_sha256,
            media_shas=media_shas_by_ch[ch_id],
        )

    # Pre-populate valid checkpoints so editing ch01 + crashing never wipes ch02
    checkpoint_entries: Dict[str, Tuple[str, ChapterRenderArtifactSchema]] = {}
    if not force:
        for ch_id, expected_key in expected_cache_keys.items():
            prior = existing_cp.get(ch_id)
            if prior is None or prior[0] != expected_key:
                continue
            prior_art = prior[1]
            mp4_abs = proj_dir / prior_art.video_path
            if (
                not mp4_abs.is_symlink()
                and mp4_abs.is_file()
                and sha256_file(mp4_abs) == prior_art.video_sha256
            ):
                checkpoint_entries[ch_id] = (expected_key, prior_art)

    rendered_chapters: List[ChapterRenderArtifactSchema] = []
    manifest_warnings: List[str] = []

    for ch_id in sb_ch_ids:
        tl_ch = tl_by_id[ch_id]
        sb_ch = sb_by_id[ch_id]
        cache_key = expected_cache_keys[ch_id]

        cached_pair = checkpoint_entries.get(ch_id)
        if cached_pair is not None and cached_pair[0] == cache_key:
            rendered_chapters.append(cached_pair[1])
            if telemetry is not None:
                telemetry.record_event("s6_render_chapter_cache_hit", {"chapter_id": ch_id})
            continue

        mp4_out = renders_dir / f"{ch_id}.mp4"
        repair_counts_by_beat: Dict[str, int] = {}
        attempt = 0
        pending_yaml_p: Optional[Path] = None
        original_yaml_bytes: Optional[bytes] = None
        try:
            while True:
                beat_plans = _build_chapter_beat_plans(
                    sb_ch=sb_ch,
                    tl_ch=tl_ch,
                    style=style,
                    width=width,
                    height=height,
                    scale=scale,
                    ai_label_enabled=ai_label_enabled,
                    ai_badge_box_px=ai_badge_box_px if ai_label_enabled else None,
                    media_data_uris=media_uris_by_ch[ch_id],
                    write_scene_html=write_scene_html,
                    scenes_dir=scenes_dir,
                )
                try:
                    backend_res = backend.render_chapter(
                        chapter_id=ch_id,
                        beat_plans=beat_plans,
                        output_mp4_path=mp4_out,
                        width=width,
                        height=height,
                        fps=tl_ch.fps,
                        ai_badge_box_px=ai_badge_box_px if ai_label_enabled else None,
                        prod=prod,
                    )
                    # Layout QA passed: commit staged YAML repair atomically with one-time .bak backup
                    if pending_yaml_p is not None and storyboard_yaml_path is not None:
                        sb_yaml_p = Path(storyboard_yaml_path)
                        bak_yaml_p = sb_yaml_p.with_name(sb_yaml_p.name + ".bak")
                        if bak_yaml_p.is_symlink():
                            raise RenderStageError(
                                "RENDER_STORYBOARD_SYMLINK",
                                f"Refusing to write storyboard backup through symlink: {bak_yaml_p.name}",
                            )
                        if not bak_yaml_p.exists() and original_yaml_bytes is not None:
                            atomic_write_text(bak_yaml_p, original_yaml_bytes.decode("utf-8"))
                        pending_yaml_p.replace(sb_yaml_p)
                        pending_yaml_p = None
                    break
                except RenderLayoutError as exc:
                    if (
                        layout_repair_fn is None
                        or storyboard_yaml_path is None
                        or stage3_recompile_fn is None
                        or attempt >= repair_cap
                    ):
                        raise
                    attempt += 1
                    patched_beat = layout_repair_fn(
                        exc.chapter_id, exc.beat_id, exc.failed_checks, attempt
                    )
                    if not patched_beat:
                        raise
                    # Transactional comment-preserving YAML patch: stage in temp file until Layout QA passes
                    sb_yaml_p = Path(storyboard_yaml_path)
                    bak_yaml_p = sb_yaml_p.with_name(sb_yaml_p.name + ".bak")
                    if bak_yaml_p.is_symlink():
                        raise RenderStageError(
                            "RENDER_STORYBOARD_SYMLINK",
                            f"Refusing to write storyboard backup through symlink: {bak_yaml_p.name}",
                        ) from exc
                    if original_yaml_bytes is None:
                        original_yaml_bytes = sb_yaml_p.read_bytes()
                    source_yaml_p = pending_yaml_p if pending_yaml_p is not None else sb_yaml_p
                    next_tmp_yaml_p = sb_yaml_p.parent / f".{sb_yaml_p.name}.repair.{attempt}.tmp.yaml"
                    try:
                        _patch_beat_in_storyboard_yaml(
                            source_yaml_p,
                            chapter_id=exc.chapter_id,
                            beat_id=exc.beat_id,
                            patched_beat=patched_beat,
                            target_path=next_tmp_yaml_p,
                        )
                        recompiled_sb = stage3_recompile_fn(next_tmp_yaml_p)
                        recompiled_map = {c.chapter_id: c for c in recompiled_sb.chapters}
                        if ch_id not in recompiled_map:
                            raise RenderStageError(
                                "RENDER_REPAIR_CHAPTER_LOST",
                                f"Stage 3 recompile after repair dropped chapter {ch_id}.",
                            ) from exc
                        sb_ch = recompiled_map[ch_id]
                        expected_beats = [b.beat_id for b in tl_ch.beats]
                        recompiled_beats = [b.beat_id for b in sb_ch.beats]
                        if recompiled_beats != expected_beats:
                            raise RenderStageError(
                                "RENDER_REPAIR_BEAT_MISMATCH",
                                f"Stage 3 recompile after repair changed beat IDs in {ch_id}: "
                                f"expected={expected_beats}, got={recompiled_beats}.",
                            ) from exc
                        # Re-validate all media_stage assets in the recompiled chapter (fail-closed)
                        repaired_shas: Dict[str, str] = {}
                        repaired_uris: Dict[str, str] = {}
                        for b in sb_ch.beats:
                            if isinstance(b.payload, MediaStagePayload):
                                _, sha_val, uri_val = _resolve_media_asset(
                                    b.payload.asset_id,
                                    project_dir=proj_dir,
                                    asset_manifest=asset_manifest,
                                    prod=prod,
                                )
                                repaired_shas[b.payload.asset_id] = sha_val
                                repaired_uris[b.payload.asset_id] = uri_val
                    except Exception:
                        if next_tmp_yaml_p.exists():
                            next_tmp_yaml_p.unlink(missing_ok=True)
                        raise
                    # Keep staged patch in pending_yaml_p; do NOT overwrite sb_yaml_p until render_chapter passes
                    if pending_yaml_p is not None and pending_yaml_p.exists():
                        pending_yaml_p.unlink(missing_ok=True)
                    pending_yaml_p = next_tmp_yaml_p
                    media_shas_by_ch[ch_id] = repaired_shas
                    media_uris_by_ch[ch_id] = repaired_uris
                    sb_by_id[ch_id] = sb_ch
                    repair_counts_by_beat[exc.beat_id] = repair_counts_by_beat.get(exc.beat_id, 0) + 1
                    cache_key = _compute_chapter_render_cache_key(
                        sb_ch=sb_ch,
                        tl_ch=tl_ch,
                        backend_name=backend.name,
                        width=width,
                        height=height,
                        scale=scale,
                        ai_label_enabled=ai_label_enabled,
                        style_sha256=style_sha256,
                        media_shas=media_shas_by_ch[ch_id],
                    )
        finally:
            if pending_yaml_p is not None and pending_yaml_p.exists():
                pending_yaml_p.unlink(missing_ok=True)

        beat_records = [
            BeatRenderRecordSchema(
                chapter_id=bp.chapter_id,
                beat_id=bp.beat_id,
                primitive=bp.beat_storyboard.payload.primitive.value,
                start_frame=bp.start_frame,
                end_frame=bp.end_frame,
                frame_count=bp.frame_count,
                breathing_tail_frames=bp.breathing_tail_frames,
                max_subtitle_lines=bp.max_subtitle_lines,
                safe_zone_bottom_px=bp.safe_zone_bottom_px,
                check_frames=bp.check_frames,
                layout_checks=backend_res.layout_checks_by_beat.get(bp.beat_id, []),
                repair_attempts=repair_counts_by_beat.get(bp.beat_id, 0),
                scene_html_path=bp.scene_html_rel,
                illustrative_badge_rendered=bp.illustrative_badge_rendered,
                media_asset_id=(
                    getattr(bp.beat_storyboard.payload, "asset_id", None)
                    if bp.beat_storyboard.payload.primitive.value == "media_stage"
                    else None
                ),
            )
            for bp in beat_plans
        ]

        ch_artifact = ChapterRenderArtifactSchema(
            chapter_id=ch_id,
            visual_hash=sb_ch.visual_hash,
            backend=backend.name,
            fps=tl_ch.fps,
            width=width,
            height=height,
            frame_count=backend_res.frame_count,
            duration_ms=tl_ch.chapter_slot_dur_ms,
            video_path=f"renders/{ch_id}.mp4",
            video_sha256=backend_res.video_sha256,
            beats=beat_records,
            warnings=list(backend_res.warnings),
        )
        rendered_chapters.append(ch_artifact)
        checkpoint_entries[ch_id] = (cache_key, ch_artifact)
        _persist_render_checkpoint(
            checkpoint_path,
            project_dir=proj_dir,
            job_id=storyboard_artifact.job_id,
            entries_by_id=checkpoint_entries,
        )

        if telemetry is not None:
            for w in ch_artifact.warnings:
                telemetry.record_warning(w)
            telemetry.record_event(
                "s6_render_chapter_done",
                {
                    "chapter_id": ch_id,
                    "backend": backend.name,
                    "frames": ch_artifact.frame_count,
                    "width": width,
                    "height": height,
                },
            )

    render_stack: Literal["playwright-cdp", "stub_dev"] = (
        "stub_dev" if backend.name == "stub_dev" else "playwright-cdp"
    )
    manifest = RenderManifestArtifact(
        job_id=storyboard_artifact.job_id,
        render_stack=render_stack,
        fps=timeline_artifact.fps,
        scale=round(float(scale), 4),
        width=width,
        height=height,
        prod_mode=prod,
        ai_label_enabled=ai_label_enabled,
        ai_badge_text=style.ai_badge.text,
        ai_badge_box_px=ai_badge_box_px,
        subtitle_style_sha256=style_sha256,
        chapters=rendered_chapters,
        warnings=manifest_warnings,
    )
    atomic_write_json(manifest_path, manifest.model_dump(mode="json"))

    if telemetry is not None:
        elapsed_ms = int(round((time.monotonic() - t0) * 1000))
        telemetry.record_stage_timing("s6_render", elapsed_ms)

    return manifest


def compile_render_file(
    storyboard_compiled_path: Path | str,
    *,
    timeline_compiled_path: Optional[Path | str] = None,
    subtitle_style_path: Optional[Path | str] = None,
    backend_name: Literal["playwright-cdp", "stub_dev"] = "playwright-cdp",
    encode_stub_mp4: bool = False,
    scale: float = 1.0,
    ai_label_enabled: bool = True,
    prod: bool = False,
    allow_degraded: bool = False,
    force: bool = False,
    write_scene_html: bool = True,
    out_dir: Optional[Path | str] = None,
    backend_override: Optional[RenderBackend] = None,
    storyboard_yaml_path: Optional[Path | str] = None,
    layout_repair_fn: Optional[BeatLayoutRepairFn] = None,
    stage3_recompile_fn: Optional[Stage3RecompileFn] = None,
    telemetry: Optional[TelemetryRecorder] = None,
) -> RenderManifestArtifact:
    """High-level entry reading `03_storyboard_compiled.json` + `05_timeline_compiled.json` -> `06_render_manifest.json`."""
    sb_p = Path(storyboard_compiled_path)
    if not sb_p.is_file():
        raise RenderStageError("STORYBOARD_COMPILED_MISSING", f"Storyboard not found: {sb_p}")
    try:
        storyboard_artifact = StoryboardCompiledArtifact.model_validate(
            json.loads(sb_p.read_text(encoding="utf-8"))
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        raise RenderStageError(
            "STORYBOARD_COMPILED_INVALID", f"Invalid 03_storyboard_compiled.json: {exc}"
        ) from exc

    proj_dir = Path(out_dir) if out_dir is not None else sb_p.parent
    tl_p = (
        Path(timeline_compiled_path)
        if timeline_compiled_path is not None
        else (proj_dir / "05_timeline_compiled.json")
    )
    if not tl_p.is_file():
        raise RenderStageError("TIMELINE_COMPILED_MISSING", f"Timeline not found: {tl_p}")
    try:
        timeline_artifact = TimelineCompiledArtifact.model_validate(
            json.loads(tl_p.read_text(encoding="utf-8"))
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        raise RenderStageError(
            "TIMELINE_COMPILED_INVALID", f"Invalid 05_timeline_compiled.json: {exc}"
        ) from exc

    try:
        style = load_subtitle_style(subtitle_style_path)
    except Exception as exc:
        raise RenderStageError(
            "SUBTITLE_STYLE_INVALID", f"Failed to load subtitle_style.json: {exc}"
        ) from exc

    if backend_override is not None:
        backend = backend_override
    elif backend_name == "playwright-cdp":
        backend = PlaywrightCdpRenderBackend()
    elif backend_name == "stub_dev":
        backend = StubDevRenderBackend(encode_mp4=encode_stub_mp4)
    else:
        raise RenderStageError("RENDER_BACKEND_UNKNOWN", f"Unsupported render backend: {backend_name!r}")

    return compile_render_stage(
        storyboard_artifact,
        timeline_artifact,
        project_dir=proj_dir,
        backend=backend,
        subtitle_style=style,
        scale=scale,
        ai_label_enabled=ai_label_enabled,
        prod=prod,
        allow_degraded=allow_degraded,
        force=force,
        write_scene_html=write_scene_html,
        storyboard_yaml_path=Path(storyboard_yaml_path) if storyboard_yaml_path is not None else None,
        layout_repair_fn=layout_repair_fn,
        stage3_recompile_fn=stage3_recompile_fn,
        telemetry=telemetry,
    )


def _cmd_render(args: argparse.Namespace) -> int:
    try:
        manifest = compile_render_file(
            args.storyboard_compiled,
            timeline_compiled_path=args.timeline,
            subtitle_style_path=args.subtitle_style,
            backend_name=args.backend,
            encode_stub_mp4=args.encode_stub_mp4,
            scale=args.scale,
            ai_label_enabled=not args.no_ai_label,
            prod=args.prod,
            allow_degraded=args.allow_degraded,
            force=args.force,
            write_scene_html=not args.no_scene_html,
            out_dir=args.out_dir,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        total_frames = sum(ch.frame_count for ch in manifest.chapters)
        print(
            f"Stage 6a Render OK: job={manifest.job_id} stack={manifest.render_stack} "
            f"{manifest.width}x{manifest.height}@{manifest.fps}fps chapters={len(manifest.chapters)} "
            f"frames={total_frames} ai_label={manifest.ai_label_enabled}"
        )
        for ch in manifest.chapters:
            for w in ch.warnings:
                print(f"  WARN [{ch.chapter_id}]: {w}")
    return 0


def add_render_subparser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "render",
        help="Stage 6a: Render 5+1 cognitive primitives into per-chapter CFR MP4s + 06_render_manifest.json",
    )
    p.add_argument("storyboard_compiled", type=str, help="Path to 03_storyboard_compiled.json")
    p.add_argument(
        "--timeline",
        type=str,
        default=None,
        help="Path to 05_timeline_compiled.json (defaults to <project_dir>/05_timeline_compiled.json)",
    )
    p.add_argument("--subtitle-style", type=str, default=None, help="Optional custom subtitle_style.json path")
    p.add_argument(
        "--backend",
        choices=["playwright-cdp", "stub_dev"],
        default="playwright-cdp",
        help="Render backend (stub_dev is strictly dev-only)",
    )
    p.add_argument(
        "--encode-stub-mp4",
        action="store_true",
        help="When using stub_dev backend, encode real CFR yuv420p MP4 via FFmpeg",
    )
    p.add_argument("--scale", type=float, default=1.0, help="Canvas scale factor (e.g. 1.0=1080p, 0.5=540p)")
    p.add_argument("--no-ai-label", action="store_true", help="Disable visible AI badge (forbidden in --prod)")
    p.add_argument("--prod", action="store_true", help="Production mode (blocks stub_dev & requires AI badge)")
    p.add_argument("--allow-degraded", action="store_true", help="Allow rendering chapters with alignment_degraded=True")
    p.add_argument("--force", action="store_true", help="Bypass incremental render cache")
    p.add_argument("--no-scene-html", action="store_true", help="Do not write inspectable renders/scenes/*.html")
    p.add_argument("--out-dir", type=str, default=None, help="Output project directory")
    p.add_argument("--json", action="store_true", help="Output 06_render_manifest.json to stdout")
    p.set_defaults(func=_cmd_render)
