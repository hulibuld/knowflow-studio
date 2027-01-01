"""M1-7 Pipeline Orchestrator: `knowflow run`, honest offline `--demo`, and dual-hash `retake`.

Implements:
1. Full pipeline orchestration (`s2_script -> s3_storyboard -> s4_voice -> s5_align -> s6_render -> s6_export`)
   with `--from-stage` / `--until-stage`, `--style-profile`, `--max-cost-usd`, and `JobLock` concurrency safety.
2. Dual-hash cascading invalidation `retake --chapter <id>`:
   - Full-file syntax & schema validation across ALL chapters first (no broken `ch02` slipping through).
   - Orphan / newly added Beat validation comparing `(chapter_id, beat_id)` between `02_script.md` and
     `03_storyboard.yaml`, fail-fast by default (`RETAKE_BEAT_MISMATCH`), with comment-preserving
     `ruamel.yaml` `--sync-storyboard` option.
   - Strict chapter isolation: storyboard-only edit never re-runs Stage 4 TTS; script edit changing
     `audio_hash` or `chapter_audio_dur_ms` marks `DIRTY` Stage 3, target chapter S4/S5/S6a, and global
     Stage 6b final export while preserving untouched chapters (and marking any edited non-target
     chapter `DIRTY` in `job.json` without recomputing it).
3. Honest offline `knowflow run --demo`:
   - Verifies SHA-256 integrity of bundled `fixtures/demo_science/demo_manifest.json`.
   - Explicitly declares `DEMO_REPLAY_NOTICE` (S2–S4 replayed from fixture; S5 alignment/timeline,
     S6a render, and S6b export + 6-item QA executed live locally) and forbids `--prod`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import ValidationError
from ruamel.yaml import YAML

from backend.core.lock import JobLock, JobLockTimeoutError
from backend.core.security import Scrubber
from backend.core.storage import atomic_write_json, atomic_write_text, sha256_file
from backend.core.telemetry import CostBudgetExceededError, CostGuard, TelemetryRecorder
from backend.providers.asr.base import AsrAlignerProvider, AsrError
from backend.providers.tts.base import TtsError, TtsProvider
from backend.qa.checks import QAProbeError
from backend.render.engine import RenderBackend, RenderError, RenderLayoutError
from backend.schemas.common import (
    ArtifactStatus,
    ChapterHashState,
    JobState,
    JobStatus,
    StageName,
)
from backend.schemas.export import ExportManifestArtifact, QAReportArtifact
from backend.schemas.render import RenderManifestArtifact
from backend.schemas.script import CompiledChapterScriptSchema, ScriptCompiledArtifact
from backend.schemas.storyboard import ChapterStoryboardSchema, StoryboardCompiledArtifact
from backend.schemas.timeline import TimelineCompiledArtifact
from backend.stages.s2_script_compiler import ScriptCompileError, compile_script_file
from backend.stages.s3_storyboard_compiler import (
    StoryboardCompileError,
    compile_storyboard_file,
)
from backend.stages.s4_voice import VoiceManifestArtifact, VoiceStageError, synthesize_voice_file
from backend.stages.s5_timeline_compiler import TimelineStageError, compile_timeline_file
from backend.stages.s6_edit_qa_export import (
    ExportStageError,
    check_ffmpeg_has_libass,
    export_final_file,
)
from backend.stages.s6_render import RenderStageError, compile_render_file

_WRAPPED_STAGE_ERRORS = (
    ScriptCompileError,
    StoryboardCompileError,
    VoiceStageError,
    TimelineStageError,
    RenderStageError,
    ExportStageError,
    TtsError,
    AsrError,
    RenderError,
    RenderLayoutError,
    QAProbeError,
)

def _load_artifact_json(path: Path, model_cls: Any, *, label: str) -> Tuple[str, Any]:
    """Load and validate an existing JSON artifact, wrapping corrupt JSON/schema into PipelineError."""
    _check_not_symlink(path, label=label)
    try:
        raw = path.read_text(encoding="utf-8")
        obj = model_cls.model_validate_json(raw)
        return raw, obj
    except (ValidationError, ValueError, OSError) as exc:
        raise PipelineError(
            "PIPELINE_ARTIFACT_INVALID",
            f"Invalid or corrupt {label}: {exc}",
        ) from exc


CHAPTER_ID_RE = re.compile(r"^ch\d{2,}$")
BEAT_ID_RE = re.compile(r"^b\d{2,}$")

STAGE_ORDER: Tuple[str, ...] = (
    "s2_script",
    "s3_storyboard",
    "s4_voice",
    "s5_align",
    "s6_render",
    "s6_export",
)

STAGE_TO_JOB_STAGE: Dict[str, StageName] = {
    "s2_script": StageName.S2_SCRIPT,
    "s3_storyboard": StageName.S3_STORYBOARD,
    "s4_voice": StageName.S4_VOICE,
    "s5_align": StageName.S5_ALIGN,
    "s6_render": StageName.S6_EXPORT,
    "s6_export": StageName.S6_EXPORT,
}

STAGE_ALIASES: Dict[str, str] = {
    "s2": "s2_script",
    "s2_script": "s2_script",
    "script": "s2_script",
    "s3": "s3_storyboard",
    "s3_storyboard": "s3_storyboard",
    "storyboard": "s3_storyboard",
    "s4": "s4_voice",
    "s4_voice": "s4_voice",
    "voice": "s4_voice",
    "tts": "s4_voice",
    "s5": "s5_align",
    "s5_align": "s5_align",
    "align": "s5_align",
    "timeline": "s5_align",
    "s6a": "s6_render",
    "s6_render": "s6_render",
    "render": "s6_render",
    "s6b": "s6_export",
    "s6_export": "s6_export",
    "export": "s6_export",
}

DEMO_REPLAY_NOTICE = (
    "DEMO_REPLAY_NOTICE: Stages S2–S4 (script compilation, storyboard compilation, voice synthesis) "
    "are replayed from offline fixture fixtures/demo_science/ (no live LLM/TTS API calls); "
    "Stages S5 (alignment/timeline + SmartSub), S6a (chapter render), and S6b (master mix + 6-item QA) "
    "are executed live locally."
)


class PipelineError(RuntimeError):
    """Structured pipeline orchestration / retake / demo error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class BeatMismatchReport:
    missing_in_storyboard: List[Tuple[str, str]] = field(default_factory=list)
    orphan_in_storyboard: List[Tuple[str, str]] = field(default_factory=list)
    missing_chapters: List[str] = field(default_factory=list)
    orphan_chapters: List[str] = field(default_factory=list)

    @property
    def has_mismatch(self) -> bool:
        return bool(
            self.missing_in_storyboard
            or self.orphan_in_storyboard
            or self.missing_chapters
            or self.orphan_chapters
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "missing_in_storyboard": [f"{c}/{b}" for c, b in self.missing_in_storyboard],
            "orphan_in_storyboard": [f"{c}/{b}" for c, b in self.orphan_in_storyboard],
            "missing_chapters": list(self.missing_chapters),
            "orphan_chapters": list(self.orphan_chapters),
        }


@dataclass
class PipelineRunResult:
    job_id: str
    job_dir: Path
    executed_stages: List[str] = field(default_factory=list)
    skipped_stages: List[str] = field(default_factory=list)
    replayed_stages: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    qa_passed: Optional[bool] = None
    final_mp4_path: Optional[Path] = None
    demo_mode: bool = False
    demo_replay_notice: Optional[str] = None
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "job_id": self.job_id,
            "job_dir": str(self.job_dir),
            "demo_mode": self.demo_mode,
            "demo_replay_notice": self.demo_replay_notice,
            "replayed_stages": list(self.replayed_stages),
            "executed_stages": list(self.executed_stages),
            "skipped_stages": list(self.skipped_stages),
            "qa_passed": self.qa_passed,
            "final_mp4_path": str(self.final_mp4_path) if self.final_mp4_path else None,
            "warnings": list(self.warnings),
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass
class RetakeResult:
    job_id: str
    job_dir: Path
    target_chapter: str
    audio_hash_changed: bool
    visual_hash_changed: bool
    audio_dur_changed: bool
    synced_storyboard: bool
    dirty_stages: List[str] = field(default_factory=list)
    executed_stages: List[str] = field(default_factory=list)
    skipped_stages: List[str] = field(default_factory=list)
    preserved_chapters: List[str] = field(default_factory=list)
    dirty_non_target_chapters: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    qa_passed: Optional[bool] = None
    final_mp4_path: Optional[Path] = None
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "job_id": self.job_id,
            "job_dir": str(self.job_dir),
            "target_chapter": self.target_chapter,
            "audio_hash_changed": self.audio_hash_changed,
            "visual_hash_changed": self.visual_hash_changed,
            "audio_dur_changed": self.audio_dur_changed,
            "synced_storyboard": self.synced_storyboard,
            "dirty_stages": list(self.dirty_stages),
            "executed_stages": list(self.executed_stages),
            "skipped_stages": list(self.skipped_stages),
            "preserved_chapters": list(self.preserved_chapters),
            "dirty_non_target_chapters": list(self.dirty_non_target_chapters),
            "qa_passed": self.qa_passed,
            "final_mp4_path": str(self.final_mp4_path) if self.final_mp4_path else None,
            "warnings": list(self.warnings),
            "elapsed_s": round(self.elapsed_s, 3),
        }


def resolve_stage_name(raw: str) -> str:
    key = (raw or "").strip().lower()
    if key not in STAGE_ALIASES:
        valid = ", ".join(STAGE_ORDER)
        raise PipelineError(
            "PIPELINE_INVALID_STAGE",
            f"Unknown stage {raw!r}. Valid stages: {valid}",
        )
    return STAGE_ALIASES[key]


def _check_not_symlink(path: Path, *, label: str) -> None:
    if path.is_symlink():
        raise PipelineError("PIPELINE_SYMLINK_FORBIDDEN", f"Refusing symlinked {label}: {path}")


def _check_inside_dir(path: Path, *, root: Path, label: str) -> Path:
    _check_not_symlink(path, label=label)
    root_res = root.resolve()
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise PipelineError("PIPELINE_PATH_ERROR", f"Cannot resolve {label}: {exc}") from exc
    try:
        resolved.relative_to(root_res)
    except ValueError as exc:
        raise PipelineError(
            "PIPELINE_PATH_ESCAPE",
            f"{label} ({path}) escapes project directory {root_res}",
        ) from exc
    return resolved


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_demo_fixture_dir() -> Path:
    return _repo_root() / "fixtures" / "demo_science"


def _load_or_init_job_state(
    project_dir: Path,
    *,
    job_id: str,
    title: Optional[str] = None,
    fps: int = 30,
    prod: bool = False,
    allow_fast_beat: bool = False,
    allow_degraded: bool = False,
    max_cost_usd: Optional[float] = None,
) -> JobState:
    job_json = project_dir / "job.json"
    if job_json.exists():
        _check_not_symlink(job_json, label="job.json")
        try:
            raw = json.loads(job_json.read_text(encoding="utf-8"))
            state = JobState.model_validate(raw)
            return state
        except Exception as exc:
            raise PipelineError(
                "PIPELINE_JOB_STATE_INVALID",
                f"Existing job.json is invalid: {exc}",
            ) from exc
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", job_id).strip("._-") or "job_default"
    return JobState(
        job_id=safe_id[:64],
        title=title or safe_id,
        status=JobStatus.CREATED,
        fps=fps,
        prod_mode=prod,
        allow_fast_beat=allow_fast_beat,
        allow_degraded=allow_degraded,
        max_cost_usd=max_cost_usd,
    )


def _save_job_state(project_dir: Path, state: JobState) -> Path:
    state.updated_at = datetime.now(timezone.utc)
    job_json = project_dir / "job.json"
    _check_not_symlink(job_json, label="job.json")
    return atomic_write_json(job_json, state.model_dump(mode="json"))


def _make_ruamel() -> YAML:
    yml = YAML()
    yml.preserve_quotes = True
    yml.indent(mapping=2, sequence=4, offset=2)
    yml.width = 120
    return yml


def _load_storyboard_yaml_raw(sb_path: Path) -> Any:
    _check_not_symlink(sb_path, label="03_storyboard.yaml")
    if not sb_path.is_file():
        raise PipelineError("RETAKE_MISSING_ARTIFACT", f"Storyboard source not found: {sb_path}")
    yml = _make_ruamel()
    try:
        data = yml.load(sb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PipelineError(
            "STORYBOARD_YAML_SYNTAX_ERROR",
            f"Full-file YAML syntax check failed for {sb_path.name}: {exc}",
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("chapters"), list):
        raise PipelineError(
            "STORYBOARD_YAML_SCHEMA_ERROR",
            f"{sb_path.name} must be a YAML mapping containing a 'chapters' list.",
        )
    return data


def detect_beat_mismatches(
    script_artifact: ScriptCompiledArtifact,
    storyboard_raw: Dict[str, Any],
) -> BeatMismatchReport:
    """Compare `(chapter_id, beat_id)` sets between compiled script and storyboard YAML."""
    report = BeatMismatchReport()

    script_chapters: Dict[str, List[str]] = {
        ch.chapter_id: [b.beat_id for b in ch.beats] for ch in script_artifact.chapters
    }
    sb_chapters: Dict[str, List[str]] = {}
    for ch_idx, ch_obj in enumerate(storyboard_raw.get("chapters") or []):
        if not isinstance(ch_obj, dict) or not isinstance(ch_obj.get("chapter_id"), str):
            raise PipelineError(
                "STORYBOARD_YAML_SCHEMA_ERROR",
                f"chapters[{ch_idx}] in 03_storyboard.yaml must have a string chapter_id.",
            )
        ch_id = ch_obj["chapter_id"].strip()
        beats = ch_obj.get("beats")
        if not isinstance(beats, list):
            raise PipelineError(
                "STORYBOARD_YAML_SCHEMA_ERROR",
                f"Chapter {ch_id} in 03_storyboard.yaml must have a 'beats' list.",
            )
        b_ids: List[str] = []
        for b_idx, b_obj in enumerate(beats):
            if not isinstance(b_obj, dict) or not isinstance(b_obj.get("beat_id"), str):
                raise PipelineError(
                    "STORYBOARD_YAML_SCHEMA_ERROR",
                    f"Chapter {ch_id} beats[{b_idx}] in 03_storyboard.yaml must have a string beat_id.",
                )
            b_ids.append(b_obj["beat_id"].strip())
        sb_chapters[ch_id] = b_ids

    for ch_id in script_chapters:
        if ch_id not in sb_chapters:
            report.missing_chapters.append(ch_id)
            for b_id in script_chapters[ch_id]:
                report.missing_in_storyboard.append((ch_id, b_id))
            continue
        sb_set = set(sb_chapters[ch_id])
        sc_set = set(script_chapters[ch_id])
        for b_id in script_chapters[ch_id]:
            if b_id not in sb_set:
                report.missing_in_storyboard.append((ch_id, b_id))
        for b_id in sb_chapters[ch_id]:
            if b_id not in sc_set:
                report.orphan_in_storyboard.append((ch_id, b_id))

    for ch_id in sb_chapters:
        if ch_id not in script_chapters:
            report.orphan_chapters.append(ch_id)
            for b_id in sb_chapters[ch_id]:
                report.orphan_in_storyboard.append((ch_id, b_id))

    return report


def _make_default_scaffold_beat(ch_id: str, beat_id: str, *, beat_idx: int) -> Dict[str, Any]:
    """Create a valid, low-containment `editorial_card` scaffold beat that passes Stage 3 gates."""
    num = beat_idx + 1
    return {
        "beat_id": beat_id,
        "primitive_min_dur_ms": 3000,
        "payload": {
            "primitive": "editorial_card",
            "title": f"要点补充 {ch_id.upper()}-{num}",
            "subtitle": "自动同步占位",
            "bullets": [
                f"对应脚本节拍 {ch_id}/{beat_id} 待补充要点",
            ],
        },
    }


def sync_storyboard_with_script(
    script_artifact: ScriptCompiledArtifact,
    storyboard_yaml_path: Path,
    *,
    save_backup: bool = True,
) -> Tuple[BeatMismatchReport, bool]:
    """Comment-preserving `ruamel.yaml` sync: prune orphan beats and scaffold newly added beats."""
    raw = _load_storyboard_yaml_raw(storyboard_yaml_path)
    mismatch = detect_beat_mismatches(script_artifact, raw)
    if not mismatch.has_mismatch:
        return mismatch, False

    if save_backup:
        bak_path = storyboard_yaml_path.with_suffix(storyboard_yaml_path.suffix + ".bak")
        _check_not_symlink(bak_path, label="storyboard backup")
        atomic_write_text(bak_path, storyboard_yaml_path.read_text(encoding="utf-8"))

    script_ch_map: Dict[str, CompiledChapterScriptSchema] = {
        ch.chapter_id: ch for ch in script_artifact.chapters
    }
    chapters_list = raw["chapters"]

    # 1. Remove orphan chapters in-place (preserving comments on surviving entries)
    for idx in range(len(chapters_list) - 1, -1, -1):
        ch_id = str(chapters_list[idx].get("chapter_id") or "").strip()
        if ch_id not in script_ch_map:
            del chapters_list[idx]

    existing_ch_by_id: Dict[str, Any] = {
        str(ch_obj.get("chapter_id") or "").strip(): ch_obj for ch_obj in chapters_list
    }

    # 2. For each script chapter, remove orphan beats and scaffold missing beats
    for sc_ch in script_artifact.chapters:
        ch_id = sc_ch.chapter_id
        sc_beat_ids = [b.beat_id for b in sc_ch.beats]
        sc_beat_set = set(sc_beat_ids)

        if ch_id not in existing_ch_by_id:
            new_ch = {
                "chapter_id": ch_id,
                "theme_id": "editorial_light",
                "beats": [
                    _make_default_scaffold_beat(ch_id, b_id, beat_idx=i)
                    for i, b_id in enumerate(sc_beat_ids)
                ],
            }
            chapters_list.append(new_ch)
            existing_ch_by_id[ch_id] = new_ch
            continue

        ch_obj = existing_ch_by_id[ch_id]
        sb_beats = ch_obj["beats"]
        # Remove orphan beats in reverse order
        for b_idx in range(len(sb_beats) - 1, -1, -1):
            b_id = str(sb_beats[b_idx].get("beat_id") or "").strip()
            if b_id not in sc_beat_set:
                del sb_beats[b_idx]

        existing_b_ids = {str(b_obj.get("beat_id") or "").strip() for b_obj in sb_beats}
        for i, b_id in enumerate(sc_beat_ids):
            if b_id not in existing_b_ids:
                sb_beats.append(_make_default_scaffold_beat(ch_id, b_id, beat_idx=i))

    yml = _make_ruamel()
    buf = io.StringIO()
    yml.dump(raw, buf)
    atomic_write_text(storyboard_yaml_path, buf.getvalue())
    return mismatch, True


def _invalidate_chapter_checkpoints(
    project_dir: Path,
    chapter_id: str,
    *,
    clear_voice: bool = False,
    clear_align: bool = False,
    clear_render: bool = False,
) -> None:
    """Remove only `chapter_id` from stage checkpoint caches so other chapters remain cached."""
    if clear_voice:
        vm_path = project_dir / "04_voice_manifest.json"
        if vm_path.is_file() and not vm_path.is_symlink():
            try:
                raw = json.loads(vm_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("chapters"), list):
                    raw["chapters"] = [
                        c for c in raw["chapters"]
                        if not (isinstance(c, dict) and c.get("chapter_id") == chapter_id)
                    ]
                    if raw["chapters"]:
                        atomic_write_json(vm_path, raw)
                    else:
                        vm_path.unlink(missing_ok=True)
            except Exception:
                pass
        vcp = project_dir / "audio" / ".voice_checkpoint.json"
        if vcp.is_file() and not vcp.is_symlink():
            try:
                raw = json.loads(vcp.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("chapters"), dict):
                    raw["chapters"].pop(chapter_id, None)
                    atomic_write_json(vcp, raw)
            except Exception:
                pass

    if clear_align:
        acp = project_dir / "subtitles" / ".align_checkpoint.json"
        if acp.is_file() and not acp.is_symlink():
            try:
                raw = json.loads(acp.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("chapters"), dict):
                    raw["chapters"].pop(chapter_id, None)
                    atomic_write_json(acp, raw)
            except Exception:
                pass

    if clear_render:
        rcp = project_dir / "renders" / ".render_checkpoint.json"
        if rcp.is_file() and not rcp.is_symlink():
            try:
                raw = json.loads(rcp.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("chapters"), dict):
                    raw["chapters"].pop(chapter_id, None)
                    atomic_write_json(rcp, raw)
            except Exception:
                pass


def _update_job_chapter_hashes(
    state: JobState,
    *,
    script_art: Optional[ScriptCompiledArtifact] = None,
    sb_art: Optional[StoryboardCompiledArtifact] = None,
    voice_art: Optional[VoiceManifestArtifact] = None,
    dirty_chapters: Optional[Set[str]] = None,
    completed_stages: Sequence[str] = (),
) -> None:
    dirty_set = dirty_chapters or set()
    if script_art is not None:
        state.script_source_sha256 = script_art.source_sha256
        for ch in script_art.chapters:
            entry = state.chapters.get(ch.chapter_id) or ChapterHashState(chapter_id=ch.chapter_id)
            entry.audio_hash = ch.audio_hash
            if ch.chapter_id in dirty_set:
                for st in (StageName.S4_VOICE, StageName.S5_ALIGN, StageName.S6_EXPORT):
                    entry.stage_status[st] = ArtifactStatus.DIRTY
            else:
                entry.stage_status[StageName.S2_SCRIPT] = ArtifactStatus.CLEAN
            state.chapters[ch.chapter_id] = entry

    if sb_art is not None:
        state.storyboard_source_sha256 = sb_art.source_sha256
        for ch in sb_art.chapters:
            entry = state.chapters.get(ch.chapter_id) or ChapterHashState(chapter_id=ch.chapter_id)
            entry.visual_hash = ch.visual_hash
            if ch.chapter_id in dirty_set:
                entry.stage_status[StageName.S6_EXPORT] = ArtifactStatus.DIRTY
            else:
                entry.stage_status[StageName.S3_STORYBOARD] = ArtifactStatus.CLEAN
            state.chapters[ch.chapter_id] = entry

    if voice_art is not None:
        for ch in voice_art.chapters:
            entry = state.chapters.get(ch.chapter_id) or ChapterHashState(chapter_id=ch.chapter_id)
            entry.chapter_audio_dur_ms = ch.duration_ms
            if ch.chapter_id not in dirty_set:
                entry.stage_status[StageName.S4_VOICE] = ArtifactStatus.CLEAN
            state.chapters[ch.chapter_id] = entry

    for st in completed_stages:
        mapped = STAGE_TO_JOB_STAGE.get(st, st) if isinstance(st, str) else st
        for ch_id, entry in state.chapters.items():
            if ch_id not in dirty_set:
                entry.stage_status[mapped] = ArtifactStatus.CLEAN


def run_demo(
    job_dir: Path | str,
    *,
    fixture_dir: Optional[Path | str] = None,
    prod: bool = False,
    hardsub: Optional[bool] = None,
    scale: float = 0.5,
    bgm_path: Optional[Path | str] = None,
    bgm_gain_db: float = -18.0,
    ffmpeg_bin: Optional[str] = None,
    ffprobe_bin: Optional[str] = None,
    lock_timeout: float = 10.0,
) -> PipelineRunResult:
    """Execute honest offline `--demo`: S2–S4 fixture replay + real S5/S6a/S6b execution (<60s)."""
    t0 = time.monotonic()
    if prod:
        raise PipelineError(
            "DEMO_PROD_FORBIDDEN",
            "--demo replays offline fixtures with dev aligner/renderer and cannot be combined with --prod.",
        )

    fix_dir = Path(fixture_dir) if fixture_dir is not None else _default_demo_fixture_dir()
    _check_not_symlink(fix_dir, label="demo fixture dir")
    manifest_p = fix_dir / "demo_manifest.json"
    if not manifest_p.is_file() or manifest_p.is_symlink():
        raise PipelineError(
            "DEMO_FIXTURE_INVALID",
            f"Demo fixture manifest missing or invalid: {manifest_p}",
        )

    try:
        demo_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PipelineError("DEMO_FIXTURE_INVALID", f"Invalid demo_manifest.json: {exc}") from exc

    files_map = demo_manifest.get("files")
    if not isinstance(files_map, dict) or not files_map:
        raise PipelineError("DEMO_FIXTURE_INVALID", "demo_manifest.json missing non-empty 'files' map.")

    required_files = {
        "02_script.md",
        "03_storyboard.yaml",
        "02_script_compiled.json",
        "03_storyboard_compiled.json",
        "04_voice_manifest.json",
    }
    missing_req = sorted(required_files - set(files_map.keys()))
    if missing_req:
        raise PipelineError(
            "DEMO_FIXTURE_INVALID",
            f"demo_manifest.json missing required fixture entries: {missing_req}",
        )

    # Verify SHA-256 of every declared fixture file (fail-closed)
    verified_files: List[Tuple[str, Path]] = []
    for rel_str, expected_sha in files_map.items():
        if not isinstance(rel_str, str) or not rel_str.strip() or Path(rel_str).is_absolute():
            raise PipelineError("DEMO_FIXTURE_INVALID", f"Invalid relative fixture path: {rel_str!r}")
        src_p = _check_inside_dir(fix_dir / rel_str, root=fix_dir, label=f"demo fixture {rel_str}")
        if not src_p.is_file():
            raise PipelineError("DEMO_INTEGRITY_ERROR", f"Missing demo fixture file: {rel_str}")
        actual_sha = sha256_file(src_p).lower()
        if actual_sha != str(expected_sha).strip().lower():
            raise PipelineError(
                "DEMO_INTEGRITY_ERROR",
                f"Demo fixture SHA-256 mismatch for {rel_str}: expected={expected_sha}, actual={actual_sha}",
            )
        verified_files.append((rel_str, src_p))

    out_dir = Path(job_dir)
    _check_not_symlink(out_dir, label="job_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    lock = JobLock(out_dir / ".knowflow.lock", timeout=lock_timeout)
    try:
        with lock:
            # Copy verified S2-S4 replay artifacts into job_dir
            for rel_str, src_p in verified_files:
                dst_p = _check_inside_dir(out_dir / rel_str, root=out_dir, label=f"demo output {rel_str}")
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)

            _, script_art = _load_artifact_json(
                out_dir / "02_script_compiled.json", ScriptCompiledArtifact, label="02_script_compiled.json"
            )
            _, sb_art = _load_artifact_json(
                out_dir / "03_storyboard_compiled.json", StoryboardCompiledArtifact, label="03_storyboard_compiled.json"
            )
            _, voice_art = _load_artifact_json(
                out_dir / "04_voice_manifest.json", VoiceManifestArtifact, label="04_voice_manifest.json"
            )

            job_state = _load_or_init_job_state(
                out_dir,
                job_id=script_art.job_id,
                title=str(demo_manifest.get("title") or "KnowFlow Offline Demo"),
                fps=30,
                prod=False,
            )
            job_state.status = JobStatus.RUNNING
            _update_job_chapter_hashes(
                job_state,
                script_art=script_art,
                sb_art=sb_art,
                voice_art=voice_art,
                completed_stages=(StageName.S2_SCRIPT, StageName.S3_STORYBOARD, StageName.S4_VOICE),
            )
            _save_job_state(out_dir, job_state)

            telemetry = TelemetryRecorder(
                job_id=job_state.job_id,
                scrubber=Scrubber(),
                cost_guard=CostGuard(max_cost_usd=0.0),
            )
            telemetry.record_event(
                "demo_replay_notice",
                {
                    "notice": DEMO_REPLAY_NOTICE,
                    "replayed_stages": ["s2_script", "s3_storyboard", "s4_voice"],
                    "executed_stages": ["s5_align", "s6_render", "s6_export"],
                },
            )

            warnings: List[str] = [DEMO_REPLAY_NOTICE]
            if hardsub is None:
                effective_hardsub = check_ffmpeg_has_libass(ffmpeg_bin or "ffmpeg")
                if not effective_hardsub:
                    fb_msg = (
                        "DEMO_HARDSUB_FALLBACK_NO_LIBASS: FFmpeg lacks libass; automatically "
                        "disabled burned-in hardsubs for --demo (sidecar captions.ass/captions.srt exported)."
                    )
                    warnings.append(fb_msg)
                    telemetry.record_warning(fb_msg)
            else:
                effective_hardsub = bool(hardsub)

            try:
                # Real Stage 5 execution (offline deterministic synthetic aligner)
                t_s5 = time.monotonic()
                tl_art = compile_timeline_file(
                    out_dir / "02_script_compiled.json",
                    voice_manifest_path=out_dir / "04_voice_manifest.json",
                    storyboard_compiled_path=out_dir / "03_storyboard_compiled.json",
                    provider_name="synthetic_dev",
                    fps=30,
                    prod=False,
                    force=True,
                    out_dir=out_dir,
                    cost_guard=telemetry.cost_guard,
                    telemetry=telemetry,
                )
                telemetry.record_stage_timing("s5_align", int((time.monotonic() - t_s5) * 1000))

                # Real Stage 6a execution (offline stub_dev with real FFmpeg MP4 encode)
                t_s6a = time.monotonic()
                rm_art = compile_render_file(
                    out_dir / "03_storyboard_compiled.json",
                    timeline_compiled_path=out_dir / "05_timeline_compiled.json",
                    backend_name="stub_dev",
                    encode_stub_mp4=True,
                    scale=scale,
                    ai_label_enabled=True,
                    prod=False,
                    force=True,
                    out_dir=out_dir,
                    telemetry=telemetry,
                )
                telemetry.record_stage_timing("s6_render", int((time.monotonic() - t_s6a) * 1000))

                # Real Stage 6b execution (master mix + loudnorm + CFR yuv420p +faststart + 6-item QA)
                t_s6b = time.monotonic()
                exp_art, qa_rep = export_final_file(
                    out_dir / "06_render_manifest.json",
                    timeline_compiled_path=out_dir / "05_timeline_compiled.json",
                    voice_manifest_path=out_dir / "04_voice_manifest.json",
                    hardsub=effective_hardsub,
                    bgm_path=bgm_path,
                    bgm_gain_db=bgm_gain_db,
                    prod=False,
                    fail_on_qa=True,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    telemetry=telemetry,
                )
                telemetry.record_stage_timing("s6_export", int((time.monotonic() - t_s6b) * 1000))
                warnings.extend(exp_art.warnings)

                _update_job_chapter_hashes(
                    job_state,
                    script_art=script_art,
                    sb_art=sb_art,
                    voice_art=voice_art,
                    completed_stages=STAGE_ORDER,
                )
                job_state.status = JobStatus.COMPLETED if qa_rep.passed else JobStatus.FAILED
                _save_job_state(out_dir, job_state)
                telemetry.save(out_dir / "telemetry.json")

                return PipelineRunResult(
                    job_id=job_state.job_id,
                    job_dir=out_dir,
                    replayed_stages=["s2_script", "s3_storyboard", "s4_voice"],
                    executed_stages=["s5_align", "s6_render", "s6_export"],
                    skipped_stages=[],
                    warnings=warnings,
                    qa_passed=qa_rep.passed,
                    final_mp4_path=out_dir / exp_art.final_mp4_path,
                    demo_mode=True,
                    demo_replay_notice=DEMO_REPLAY_NOTICE,
                    elapsed_s=time.monotonic() - t0,
                )
            except Exception as exc:
                job_state.status = JobStatus.FAILED
                _save_job_state(out_dir, job_state)
                telemetry.record_exception("run_demo", exc)
                telemetry.save(out_dir / "telemetry.json")
                raise
    except JobLockTimeoutError as exc:
        raise PipelineError("PIPELINE_LOCK_FAILED", str(exc)) from exc
    except CostBudgetExceededError as exc:
        raise PipelineError("COST_BUDGET_EXCEEDED", str(exc)) from exc
    except (ValidationError, json.JSONDecodeError) as exc:
        raise PipelineError("PIPELINE_ARTIFACT_INVALID", f"Invalid or corrupt JSON/schema artifact: {exc}") from exc
    except _WRAPPED_STAGE_ERRORS as exc:
        raise PipelineError(getattr(exc, "code", None) or getattr(exc, "error_code", exc.__class__.__name__), getattr(exc, "message", str(exc))) from exc


def run_pipeline(
    job_dir: Path | str,
    *,
    input_path: Optional[Path | str] = None,
    job_id: Optional[str] = None,
    from_stage: str = "s2_script",
    until_stage: str = "s6_export",
    style_profile_dir: Optional[Path | str] = None,
    prod: bool = False,
    allow_fast_beat: bool = False,
    allow_degraded: bool = False,
    voice_provider: Literal["fish_audio", "edge_tts"] = "fish_audio",
    voice_id: str = "default",
    aligner_provider: Literal["qwen3_aligner", "synthetic_dev"] = "qwen3_aligner",
    aligner_url: Optional[str] = None,
    render_stack: Literal["playwright-cdp", "stub_dev"] = "playwright-cdp",
    encode_stub_mp4: bool = True,
    scale: float = 1.0,
    fps: int = 30,
    hardsub: bool = True,
    bgm_path: Optional[Path | str] = None,
    bgm_gain_db: float = -18.0,
    max_cost_usd: Optional[float] = None,
    force: bool = False,
    fail_on_qa: bool = True,
    voice_provider_override: Optional[TtsProvider] = None,
    aligner_provider_override: Optional[AsrAlignerProvider] = None,
    render_backend_override: Optional[RenderBackend] = None,
    ffmpeg_bin: Optional[str] = None,
    ffprobe_bin: Optional[str] = None,
    lock_timeout: float = 10.0,
) -> PipelineRunResult:
    """Run KnowFlow Studio pipeline over a stage slice `[from_stage .. until_stage]`."""
    t0 = time.monotonic()
    start_st = resolve_stage_name(from_stage)
    end_st = resolve_stage_name(until_stage)
    start_idx = STAGE_ORDER.index(start_st)
    end_idx = STAGE_ORDER.index(end_st)
    if start_idx > end_idx:
        raise PipelineError(
            "PIPELINE_INVALID_STAGE",
            f"--from-stage ({start_st}) cannot come after --until-stage ({end_st}).",
        )
    active_stages = list(STAGE_ORDER[start_idx : end_idx + 1])

    proj_dir = Path(job_dir)
    _check_not_symlink(proj_dir, label="job_dir")
    proj_dir.mkdir(parents=True, exist_ok=True)

    lock = JobLock(proj_dir / ".knowflow.lock", timeout=lock_timeout)
    try:
        with lock:
            # Handle optional input markdown file
            source_doc_path: Optional[Path] = None
            script_md = proj_dir / "02_script.md"
            if input_path is not None:
                in_p = Path(input_path)
                _check_not_symlink(in_p, label="input_path")
                if not in_p.is_file():
                    raise PipelineError("PIPELINE_MISSING_SOURCE", f"Input file not found: {in_p}")
                text = in_p.read_text(encoding="utf-8")
                if "## Chapter [" in text and "### Beat [" in text:
                    if in_p.resolve() != script_md.resolve():
                        atomic_write_text(script_md, text)
                else:
                    src_dst = proj_dir / "01_source.md"
                    if in_p.resolve() != src_dst.resolve():
                        atomic_write_text(src_dst, text)
                    source_doc_path = src_dst
            elif (proj_dir / "01_source.md").is_file():
                _check_not_symlink(proj_dir / "01_source.md", label="01_source.md")
                source_doc_path = proj_dir / "01_source.md"

            resolved_job_id = job_id or proj_dir.name or "job_knowflow"
            job_state = _load_or_init_job_state(
                proj_dir,
                job_id=resolved_job_id,
                fps=fps,
                prod=prod,
                allow_fast_beat=allow_fast_beat,
                allow_degraded=allow_degraded,
                max_cost_usd=max_cost_usd,
            )
            job_state.status = JobStatus.RUNNING
            job_state.prod_mode = prod
            if max_cost_usd is not None:
                job_state.max_cost_usd = max_cost_usd
            _save_job_state(proj_dir, job_state)

            cost_guard = CostGuard(max_cost_usd=max_cost_usd)
            telemetry = TelemetryRecorder(
                job_id=job_state.job_id,
                scrubber=Scrubber(),
                cost_guard=cost_guard,
            )

            executed: List[str] = []
            skipped: List[str] = [s for s in STAGE_ORDER if s not in active_stages]
            warnings: List[str] = []
            script_art: Optional[ScriptCompiledArtifact] = None
            sb_art: Optional[StoryboardCompiledArtifact] = None
            voice_art: Optional[VoiceManifestArtifact] = None
            qa_passed: Optional[bool] = None
            final_mp4_path: Optional[Path] = None

            try:
                # Guard against symlinked compiled artifacts anywhere in proj_dir
                for _art_name in (
                    "02_script_compiled.json",
                    "03_storyboard_compiled.json",
                    "04_voice_manifest.json",
                    "05_timeline_compiled.json",
                    "06_render_manifest.json",
                ):
                    _check_not_symlink(proj_dir / _art_name, label=_art_name)

                # Stage 2: Script compile
                if "s2_script" in active_stages:
                    _check_not_symlink(script_md, label="02_script.md")
                    if not script_md.is_file():
                        raise PipelineError(
                            "PIPELINE_SCRIPT_REQUIRED",
                            f"Missing 02_script.md in {proj_dir}. Provide a script markdown with "
                            "`## Chapter [ch01]` / `### Beat [b01]` or generate it before compiling.",
                        )
                    t_s = time.monotonic()
                    res_s2 = compile_script_file(
                        script_md,
                        output_path=proj_dir / "02_script_compiled.json",
                        job_id=job_state.job_id,
                        style_profile_dir=style_profile_dir,
                        allow_fast_beat=allow_fast_beat,
                        voice_id=voice_id,
                    )
                    script_art = ScriptCompiledArtifact.model_validate(res_s2.artifact)
                    warnings.extend(res_s2.warnings)
                    executed.append(StageName.S2_SCRIPT.value)
                    telemetry.record_stage_timing("s2_script", int((time.monotonic() - t_s) * 1000))
                    _update_job_chapter_hashes(job_state, script_art=script_art, completed_stages=(StageName.S2_SCRIPT,))
                    _save_job_state(proj_dir, job_state)

                # Stage 3: Storyboard compile
                if "s3_storyboard" in active_stages:
                    if (proj_dir / "02_script_compiled.json").is_file():
                        _load_artifact_json(
                            proj_dir / "02_script_compiled.json",
                            ScriptCompiledArtifact,
                            label="02_script_compiled.json",
                        )
                    sb_yaml = proj_dir / "03_storyboard.yaml"
                    _check_not_symlink(sb_yaml, label="03_storyboard.yaml")
                    if not sb_yaml.is_file():
                        raise PipelineError("PIPELINE_MISSING_SOURCE", f"Missing 03_storyboard.yaml in {proj_dir}")
                    t_s = time.monotonic()
                    res_s3 = compile_storyboard_file(
                        sb_yaml,
                        script_compiled_path=proj_dir / "02_script_compiled.json",
                        output_path=proj_dir / "03_storyboard_compiled.json",
                        job_id=job_state.job_id,
                        source_doc_path=source_doc_path,
                        style_profile_dir=style_profile_dir,
                        prod=prod,
                    )
                    sb_art = StoryboardCompiledArtifact.model_validate(res_s3.artifact)
                    warnings.extend(res_s3.warnings)
                    executed.append(StageName.S3_STORYBOARD.value)
                    telemetry.record_stage_timing("s3_storyboard", int((time.monotonic() - t_s) * 1000))
                    _update_job_chapter_hashes(job_state, sb_art=sb_art, completed_stages=(StageName.S3_STORYBOARD,))
                    _save_job_state(proj_dir, job_state)

                # Stage 4: Voice synthesis
                if "s4_voice" in active_stages:
                    if (proj_dir / "02_script_compiled.json").is_file():
                        _load_artifact_json(
                            proj_dir / "02_script_compiled.json",
                            ScriptCompiledArtifact,
                            label="02_script_compiled.json",
                        )
                    t_s = time.monotonic()
                    rem_budget = (
                        max(0.0, max_cost_usd - cost_guard.spent_usd)
                        if max_cost_usd is not None
                        else None
                    )
                    voice_art = synthesize_voice_file(
                        proj_dir / "02_script_compiled.json",
                        provider_name=voice_provider,
                        voice_id=voice_id,
                        prod=prod,
                        max_cost_usd=rem_budget,
                        force=force,
                        out_dir=proj_dir,
                        provider_override=voice_provider_override,
                        cost_guard=cost_guard,
                        telemetry=telemetry,
                    )
                    executed.append(StageName.S4_VOICE.value)
                    telemetry.record_stage_timing("s4_voice", int((time.monotonic() - t_s) * 1000))
                    _update_job_chapter_hashes(job_state, voice_art=voice_art, completed_stages=(StageName.S4_VOICE,))
                    _save_job_state(proj_dir, job_state)

                # Stage 5: Forced alignment & timeline compile
                if "s5_align" in active_stages:
                    if (proj_dir / "02_script_compiled.json").is_file():
                        _load_artifact_json(
                            proj_dir / "02_script_compiled.json",
                            ScriptCompiledArtifact,
                            label="02_script_compiled.json",
                        )
                    if (proj_dir / "04_voice_manifest.json").is_file():
                        _load_artifact_json(
                            proj_dir / "04_voice_manifest.json",
                            VoiceManifestArtifact,
                            label="04_voice_manifest.json",
                        )
                    if (proj_dir / "03_storyboard_compiled.json").is_file():
                        _load_artifact_json(
                            proj_dir / "03_storyboard_compiled.json",
                            StoryboardCompiledArtifact,
                            label="03_storyboard_compiled.json",
                        )
                    t_s = time.monotonic()
                    rem_budget = (
                        max(0.0, max_cost_usd - cost_guard.spent_usd)
                        if max_cost_usd is not None
                        else None
                    )
                    compile_timeline_file(
                        proj_dir / "02_script_compiled.json",
                        voice_manifest_path=proj_dir / "04_voice_manifest.json",
                        storyboard_compiled_path=(
                            proj_dir / "03_storyboard_compiled.json"
                            if (proj_dir / "03_storyboard_compiled.json").is_file()
                            else None
                        ),
                        provider_name=aligner_provider,
                        api_url=aligner_url,
                        fps=fps,
                        max_cost_usd=rem_budget,
                        prod=prod,
                        force=force,
                        out_dir=proj_dir,
                        provider_override=aligner_provider_override,
                        cost_guard=cost_guard,
                        telemetry=telemetry,
                    )
                    executed.append(StageName.S5_ALIGN.value)
                    telemetry.record_stage_timing("s5_align", int((time.monotonic() - t_s) * 1000))
                    _update_job_chapter_hashes(job_state, completed_stages=(StageName.S5_ALIGN,))
                    _save_job_state(proj_dir, job_state)

                # Stage 6a: Render chapters
                if "s6_render" in active_stages:
                    if (proj_dir / "03_storyboard_compiled.json").is_file():
                        _load_artifact_json(
                            proj_dir / "03_storyboard_compiled.json",
                            StoryboardCompiledArtifact,
                            label="03_storyboard_compiled.json",
                        )
                    if (proj_dir / "05_timeline_compiled.json").is_file():
                        _load_artifact_json(
                            proj_dir / "05_timeline_compiled.json",
                            TimelineCompiledArtifact,
                            label="05_timeline_compiled.json",
                        )
                    t_s = time.monotonic()
                    compile_render_file(
                        proj_dir / "03_storyboard_compiled.json",
                        timeline_compiled_path=proj_dir / "05_timeline_compiled.json",
                        backend_name=render_stack,
                        encode_stub_mp4=encode_stub_mp4,
                        scale=scale,
                        ai_label_enabled=True,
                        prod=prod,
                        allow_degraded=allow_degraded,
                        force=force,
                        out_dir=proj_dir,
                        backend_override=render_backend_override,
                        telemetry=telemetry,
                    )
                    executed.append("s6_render")
                    telemetry.record_stage_timing("s6_render", int((time.monotonic() - t_s) * 1000))
                    _save_job_state(proj_dir, job_state)

                # Stage 6b: Master mix, mux & 6-item QA
                if "s6_export" in active_stages:
                    if (proj_dir / "06_render_manifest.json").is_file():
                        _load_artifact_json(
                            proj_dir / "06_render_manifest.json",
                            RenderManifestArtifact,
                            label="06_render_manifest.json",
                        )
                    if (proj_dir / "05_timeline_compiled.json").is_file():
                        _load_artifact_json(
                            proj_dir / "05_timeline_compiled.json",
                            TimelineCompiledArtifact,
                            label="05_timeline_compiled.json",
                        )
                    if (proj_dir / "04_voice_manifest.json").is_file():
                        _load_artifact_json(
                            proj_dir / "04_voice_manifest.json",
                            VoiceManifestArtifact,
                            label="04_voice_manifest.json",
                        )
                    t_s = time.monotonic()
                    exp_art, qa_rep = export_final_file(
                        proj_dir / "06_render_manifest.json",
                        timeline_compiled_path=proj_dir / "05_timeline_compiled.json",
                        voice_manifest_path=proj_dir / "04_voice_manifest.json",
                        hardsub=hardsub,
                        bgm_path=bgm_path,
                        bgm_gain_db=bgm_gain_db,
                        prod=prod,
                        allow_degraded=allow_degraded,
                        fail_on_qa=fail_on_qa,
                        ffmpeg_bin=ffmpeg_bin,
                        ffprobe_bin=ffprobe_bin,
                        telemetry=telemetry,
                    )
                    qa_passed = qa_rep.passed
                    final_mp4_path = proj_dir / exp_art.final_mp4_path
                    warnings.extend(exp_art.warnings)
                    executed.append(StageName.S6_EXPORT.value)
                    telemetry.record_stage_timing("s6_export", int((time.monotonic() - t_s) * 1000))
                    _update_job_chapter_hashes(job_state, completed_stages=(StageName.S6_EXPORT,))

                job_state.status = JobStatus.COMPLETED if (qa_passed is None or qa_passed) else JobStatus.FAILED
                _save_job_state(proj_dir, job_state)
                telemetry.save(proj_dir / "telemetry.json")

                return PipelineRunResult(
                    job_id=job_state.job_id,
                    job_dir=proj_dir,
                    executed_stages=executed,
                    skipped_stages=skipped,
                    warnings=warnings,
                    qa_passed=qa_passed,
                    final_mp4_path=final_mp4_path,
                    elapsed_s=time.monotonic() - t0,
                )
            except Exception as exc:
                job_state.status = JobStatus.FAILED
                _save_job_state(proj_dir, job_state)
                telemetry.record_exception("run_pipeline", exc)
                telemetry.save(proj_dir / "telemetry.json")
                raise
    except JobLockTimeoutError as exc:
        raise PipelineError("PIPELINE_LOCK_FAILED", str(exc)) from exc
    except CostBudgetExceededError as exc:
        raise PipelineError("COST_BUDGET_EXCEEDED", str(exc)) from exc
    except (ValidationError, json.JSONDecodeError) as exc:
        raise PipelineError("PIPELINE_ARTIFACT_INVALID", f"Invalid or corrupt JSON/schema artifact: {exc}") from exc
    except _WRAPPED_STAGE_ERRORS as exc:
        raise PipelineError(getattr(exc, "code", None) or getattr(exc, "error_code", exc.__class__.__name__), getattr(exc, "message", str(exc))) from exc


def retake_chapter(
    job_dir: Path | str,
    *,
    chapter_id: str,
    sync_storyboard: bool = False,
    style_profile_dir: Optional[Path | str] = None,
    prod: bool = False,
    allow_fast_beat: bool = False,
    allow_degraded: bool = False,
    voice_provider: Literal["fish_audio", "edge_tts"] = "fish_audio",
    voice_id: str = "default",
    aligner_provider: Literal["qwen3_aligner", "synthetic_dev"] = "qwen3_aligner",
    aligner_url: Optional[str] = None,
    render_stack: Literal["playwright-cdp", "stub_dev"] = "playwright-cdp",
    encode_stub_mp4: bool = True,
    scale: Optional[float] = None,
    fps: int = 30,
    hardsub: bool = True,
    bgm_path: Optional[Path | str] = None,
    bgm_gain_db: float = -18.0,
    max_cost_usd: Optional[float] = None,
    force: bool = False,
    fail_on_qa: bool = True,
    voice_provider_override: Optional[TtsProvider] = None,
    aligner_provider_override: Optional[AsrAlignerProvider] = None,
    render_backend_override: Optional[RenderBackend] = None,
    ffmpeg_bin: Optional[str] = None,
    ffprobe_bin: Optional[str] = None,
    lock_timeout: float = 10.0,
) -> RetakeResult:
    """Dual-hash chapter retake with full-file syntax gate, orphan/new beat check, and chapter isolation."""
    t0 = time.monotonic()
    ch_target = (chapter_id or "").strip()
    if not CHAPTER_ID_RE.match(ch_target):
        raise PipelineError(
            "RETAKE_INVALID_CHAPTER_ID",
            f"Invalid chapter_id {chapter_id!r}; expected pattern ^ch\\d{{2,}}$ (e.g. ch01).",
        )

    proj_dir = Path(job_dir)
    _check_not_symlink(proj_dir, label="job_dir")
    if not proj_dir.is_dir():
        raise PipelineError("RETAKE_MISSING_ARTIFACT", f"Job directory does not exist: {proj_dir}")

    script_md = proj_dir / "02_script.md"
    sb_yaml = proj_dir / "03_storyboard.yaml"
    _check_not_symlink(script_md, label="02_script.md")
    _check_not_symlink(sb_yaml, label="03_storyboard.yaml")
    if not script_md.is_file():
        raise PipelineError("RETAKE_MISSING_ARTIFACT", f"Missing 02_script.md in {proj_dir}")
    if not sb_yaml.is_file():
        raise PipelineError("RETAKE_MISSING_ARTIFACT", f"Missing 03_storyboard.yaml in {proj_dir}")

    source_doc_path = proj_dir / "01_source.md" if (proj_dir / "01_source.md").is_file() else None
    if source_doc_path is not None:
        _check_not_symlink(source_doc_path, label="01_source.md")

    lock = JobLock(proj_dir / ".knowflow.lock", timeout=lock_timeout)
    try:
        with lock:
            # Snapshot previous committed artifacts BEFORE recompiling
            prev_script: Optional[ScriptCompiledArtifact] = None
            prev_sb: Optional[StoryboardCompiledArtifact] = None
            prev_voice: Optional[VoiceManifestArtifact] = None
            prev_timeline: Optional[TimelineCompiledArtifact] = None
            prev_render: Optional[RenderManifestArtifact] = None
            prev_script_raw: Optional[str] = None
            prev_sb_raw: Optional[str] = None
            prev_voice_raw: Optional[str] = None

            if (proj_dir / "02_script_compiled.json").is_file():
                prev_script_raw, prev_script = _load_artifact_json(
                    proj_dir / "02_script_compiled.json", ScriptCompiledArtifact, label="02_script_compiled.json"
                )
            if (proj_dir / "03_storyboard_compiled.json").is_file():
                prev_sb_raw, prev_sb = _load_artifact_json(
                    proj_dir / "03_storyboard_compiled.json", StoryboardCompiledArtifact, label="03_storyboard_compiled.json"
                )
            if (proj_dir / "04_voice_manifest.json").is_file():
                prev_voice_raw, prev_voice = _load_artifact_json(
                    proj_dir / "04_voice_manifest.json", VoiceManifestArtifact, label="04_voice_manifest.json"
                )
            if (proj_dir / "05_timeline_compiled.json").is_file():
                _, prev_timeline = _load_artifact_json(
                    proj_dir / "05_timeline_compiled.json", TimelineCompiledArtifact, label="05_timeline_compiled.json"
                )
            if (proj_dir / "06_render_manifest.json").is_file():
                _, prev_render = _load_artifact_json(
                    proj_dir / "06_render_manifest.json", RenderManifestArtifact, label="06_render_manifest.json"
                )

            job_state = _load_or_init_job_state(
                proj_dir,
                job_id=(prev_script.job_id if prev_script else proj_dir.name),
                fps=fps,
                prod=prod,
                allow_fast_beat=allow_fast_beat,
                allow_degraded=allow_degraded,
                max_cost_usd=max_cost_usd,
            )

            # 1. FULL-FILE SYNTAX & SCHEMA VALIDATION FIRST (across ALL chapters!)
            # Compile full script to a staged temp path first so broken storyboard never corrupts compiled JSON
            staged_s2_path = proj_dir / f".02_script_compiled.retake.{ch_target}.tmp.json"
            staged_s3_path = proj_dir / f".03_storyboard_compiled.retake.{ch_target}.tmp.json"
            warnings: List[str] = []
            synced_storyboard = False
            try:
                res_s2_full = compile_script_file(
                    script_md,
                    output_path=staged_s2_path,
                    job_id=job_state.job_id,
                    style_profile_dir=style_profile_dir,
                    allow_fast_beat=allow_fast_beat,
                    voice_id=voice_id,
                )
                full_script_art = ScriptCompiledArtifact.model_validate(res_s2_full.artifact)
                warnings.extend(res_s2_full.warnings)

                full_sc_by_id = {c.chapter_id: c for c in full_script_art.chapters}
                if ch_target not in full_sc_by_id:
                    raise PipelineError(
                        "RETAKE_UNKNOWN_CHAPTER",
                        f"Chapter {ch_target!r} not found in 02_script.md (available: {list(full_sc_by_id.keys())}).",
                    )

                # Full-file YAML syntax check on 03_storyboard.yaml BEFORE beat mismatch check
                sb_raw = _load_storyboard_yaml_raw(sb_yaml)

                # 2. Orphan / Newly Added Beat validation across ALL chapters
                mismatch = detect_beat_mismatches(full_script_art, sb_raw)
                if mismatch.has_mismatch:
                    if not sync_storyboard:
                        detail = json.dumps(mismatch.to_dict(), ensure_ascii=False)
                        raise PipelineError(
                            "RETAKE_BEAT_MISMATCH",
                            f"Script and storyboard beat IDs do not match ({detail}). "
                            "Fix manually or re-run with --sync-storyboard.",
                        )
                    _, synced_storyboard = sync_storyboard_with_script(
                        full_script_art, sb_yaml, save_backup=True
                    )
                    warnings.append(
                        f"RETAKE_STORYBOARD_SYNCED: {json.dumps(mismatch.to_dict(), ensure_ascii=False)}"
                    )

                # Full-file Stage 3 validation across ALL chapters
                res_s3_full = compile_storyboard_file(
                    sb_yaml,
                    script_compiled_path=staged_s2_path,
                    output_path=staged_s3_path,
                    job_id=job_state.job_id,
                    source_doc_path=source_doc_path,
                    style_profile_dir=style_profile_dir,
                    prod=prod,
                )
                full_sb_art = StoryboardCompiledArtifact.model_validate(res_s3_full.artifact)
                warnings.extend(res_s3_full.warnings)
            finally:
                staged_s2_path.unlink(missing_ok=True)
                staged_s3_path.unlink(missing_ok=True)

            # 3. Dual-Hash Diff & Chapter Isolation
            prev_sc_by_id = {c.chapter_id: c for c in prev_script.chapters} if prev_script else {}
            prev_sb_by_id = {c.chapter_id: c for c in prev_sb.chapters} if prev_sb else {}
            prev_vc_by_id = {c.chapter_id: c for c in prev_voice.chapters} if prev_voice else {}
            prev_rm_by_id = {c.chapter_id: c for c in prev_render.chapters} if prev_render else {}

            new_target_sc = full_sc_by_id[ch_target]
            full_sb_by_id = {c.chapter_id: c for c in full_sb_art.chapters}
            new_target_sb = full_sb_by_id[ch_target]

            prev_audio_hash = (
                prev_vc_by_id[ch_target].audio_hash
                if ch_target in prev_vc_by_id
                else (prev_sc_by_id[ch_target].audio_hash if ch_target in prev_sc_by_id else None)
            )
            prev_visual_hash = (
                prev_rm_by_id[ch_target].visual_hash
                if ch_target in prev_rm_by_id
                else (prev_sb_by_id[ch_target].visual_hash if ch_target in prev_sb_by_id else None)
            )
            prev_audio_dur_ms = (
                prev_vc_by_id[ch_target].duration_ms if ch_target in prev_vc_by_id else None
            )

            # Check if target chapter WAV is missing on disk
            target_wav_ok = False
            if ch_target in prev_vc_by_id:
                wav_p = proj_dir / prev_vc_by_id[ch_target].wav_path
                target_wav_ok = wav_p.is_file() and not wav_p.is_symlink()

            audio_hash_changed = (
                force
                or prev_audio_hash is None
                or prev_audio_hash != new_target_sc.audio_hash
                or not target_wav_ok
            )
            visual_hash_changed = (
                force
                or prev_visual_hash is None
                or prev_visual_hash != new_target_sb.visual_hash
                or ch_target not in prev_rm_by_id
            )
            prev_min_durs = (
                [(b.beat_id, b.primitive_min_dur_ms) for b in prev_sb_by_id[ch_target].beats]
                if ch_target in prev_sb_by_id
                else None
            )
            new_min_durs = [(b.beat_id, b.primitive_min_dur_ms) for b in new_target_sb.beats]
            min_dur_changed = (prev_min_durs is None) or (prev_min_durs != new_min_durs)

            # Preserve untouched non-target chapters' previous compiled slices so ONLY ch_target recomputes
            dirty_non_target_chapters: List[str] = []
            non_target_script_dirty = False
            non_target_sb_dirty = False
            preserved_chapters: List[str] = []
            merged_sc_chapters: List[CompiledChapterScriptSchema] = []
            merged_sb_chapters: List[ChapterStoryboardSchema] = []

            for sc_ch in full_script_art.chapters:
                cid = sc_ch.chapter_id
                sb_ch = full_sb_by_id[cid]
                if cid == ch_target:
                    merged_sc_chapters.append(sc_ch)
                    merged_sb_chapters.append(sb_ch)
                    continue
                preserved_chapters.append(cid)
                # Detect if non-target chapter was also edited
                prev_c_sc = prev_sc_by_id.get(cid)
                prev_c_sb = prev_sb_by_id.get(cid)
                non_target_dirty = False
                if prev_c_sc is not None and prev_c_sc.audio_hash != sc_ch.audio_hash:
                    non_target_dirty = True
                    non_target_script_dirty = True
                if prev_c_sb is not None and prev_c_sb.visual_hash != sb_ch.visual_hash:
                    non_target_dirty = True
                    non_target_sb_dirty = True
                if non_target_dirty:
                    dirty_non_target_chapters.append(cid)
                    warnings.append(
                        f"RETAKE_NON_TARGET_CHAPTER_DIRTY: {cid} has unapplied edits; preserved previous "
                        f"compiled artifacts during retake --chapter {ch_target}."
                    )
                merged_sc_chapters.append(prev_c_sc if prev_c_sc is not None else sc_ch)
                merged_sb_chapters.append(prev_c_sb if prev_c_sb is not None else sb_ch)

            eff_sc_sha = (
                prev_script.source_sha256
                if (non_target_script_dirty and prev_script is not None)
                else full_script_art.source_sha256
            )
            eff_sb_sha = (
                prev_sb.source_sha256
                if (non_target_sb_dirty and prev_sb is not None)
                else full_sb_art.source_sha256
            )
            effective_script = full_script_art.model_copy(
                update={"source_sha256": eff_sc_sha, "chapters": merged_sc_chapters}
            )
            effective_sb = full_sb_art.model_copy(
                update={"source_sha256": eff_sb_sha, "chapters": merged_sb_chapters}
            )
            cost_guard = CostGuard(max_cost_usd=max_cost_usd)
            telemetry = TelemetryRecorder(
                job_id=job_state.job_id,
                scrubber=Scrubber(),
                cost_guard=cost_guard,
            )
            job_state.status = JobStatus.RUNNING
            job_state.prod_mode = prod
            if max_cost_usd is not None:
                job_state.max_cost_usd = max_cost_usd
            _save_job_state(proj_dir, job_state)

            compiled_written = False
            s4_committed = False
            effective_scale = scale if scale is not None else (prev_render.scale if prev_render is not None else 1.0)

            try:
                dirty_stages: List[str] = []
                executed_stages: List[str] = [StageName.S2_SCRIPT.value, StageName.S3_STORYBOARD.value]
                skipped_stages: List[str] = []

                if audio_hash_changed:
                    dirty_stages.extend([
                        StageName.S3_STORYBOARD.value,
                        StageName.S4_VOICE.value,
                        StageName.S5_ALIGN.value,
                        "s6_render",
                        "s6_export",
                    ])
                elif min_dur_changed:
                    dirty_stages.extend([StageName.S5_ALIGN.value, "s6_render", "s6_export"])
                elif visual_hash_changed:
                    dirty_stages.extend(["s6_render", "s6_export"])
                else:
                    dirty_stages.append(StageName.S6_EXPORT.value)

                # Invalidate ONLY target chapter checkpoints if --force was explicitly passed
                if force:
                    _invalidate_chapter_checkpoints(
                        proj_dir,
                        ch_target,
                        clear_voice=True,
                        clear_align=True,
                        clear_render=True,
                    )

                # 4. Stage 4 Voice: ONLY run if audio_hash changed! (Storyboard-only edit NEVER runs TTS)
                voice_art: Optional[VoiceManifestArtifact] = prev_voice
                audio_dur_changed = False
                if audio_hash_changed:
                    t_s4 = time.monotonic()
                    rem_budget = (
                        max(0.0, max_cost_usd - cost_guard.spent_usd)
                        if max_cost_usd is not None
                        else None
                    )
                    other_ch_ids = [c.chapter_id for c in effective_script.chapters if c.chapter_id != ch_target]
                    can_isolate_target_tts = (
                        prev_voice is not None
                        and all(cid in prev_vc_by_id for cid in other_ch_ids)
                    )
                    if can_isolate_target_tts:
                        # Strictly isolate TTS to ONLY ch_target inside a same-FS temp directory so
                        # proj_dir/04_voice_manifest.json and audio/.voice_checkpoint.json are NEVER
                        # overwritten or truncated if synthesis fails or is interrupted mid-way!
                        target_only_script = effective_script.model_copy(update={"chapters": [new_target_sc]})
                        dest_audio_dir = proj_dir / "audio"
                        _check_not_symlink(dest_audio_dir, label="audio dir")
                        dest_wav_path = _check_inside_dir(
                            dest_audio_dir / f"{ch_target}.wav",
                            root=proj_dir,
                            label=f"audio/{ch_target}.wav",
                        )
                        with tempfile.TemporaryDirectory(
                            prefix=f".retake_s4_{ch_target}_", dir=str(proj_dir)
                        ) as tmp_s4_str:
                            tmp_s4_dir = Path(tmp_s4_str)
                            slice_script_p = tmp_s4_dir / "02_script_compiled.json"
                            atomic_write_json(slice_script_p, target_only_script.model_dump(mode="json"))
                            target_voice_art = synthesize_voice_file(
                                slice_script_p,
                                provider_name=voice_provider,
                                voice_id=voice_id,
                                prod=prod,
                                max_cost_usd=rem_budget,
                                force=True,
                                out_dir=tmp_s4_dir,
                                provider_override=voice_provider_override,
                                cost_guard=cost_guard,
                                telemetry=telemetry,
                            )
                            new_target_vc = target_voice_art.chapters[0]
                            tmp_wav_path = tmp_s4_dir / new_target_vc.wav_path
                            dest_audio_dir.mkdir(parents=True, exist_ok=True)
                            backup_wav_path: Optional[Path] = None
                            if dest_wav_path.is_file() and not dest_wav_path.is_symlink():
                                backup_wav_path = tmp_s4_dir / f"{ch_target}.prev.wav"
                                shutil.copy2(dest_wav_path, backup_wav_path)
                            new_target_vc = new_target_vc.model_copy(
                                update={"wav_path": f"audio/{ch_target}.wav"}
                            )
                            merged_vc_chapters = [
                                new_target_vc if c.chapter_id == ch_target else prev_vc_by_id[c.chapter_id]
                                for c in effective_script.chapters
                            ]
                            voice_art = prev_voice.model_copy(
                                update={
                                    "script_source_sha256": effective_script.source_sha256,
                                    "chapters": merged_vc_chapters,
                                    "total_duration_ms": sum(c.duration_ms for c in merged_vc_chapters),
                                    "total_cost_usd": round(sum(c.cost_usd for c in merged_vc_chapters), 6),
                                }
                            )
                            os.replace(tmp_wav_path, dest_wav_path)
                            try:
                                atomic_write_json(proj_dir / "04_voice_manifest.json", voice_art.model_dump(mode="json"))
                                atomic_write_json(proj_dir / "02_script_compiled.json", effective_script.model_dump(mode="json"))
                                atomic_write_json(proj_dir / "03_storyboard_compiled.json", effective_sb.model_dump(mode="json"))
                            except Exception:
                                if backup_wav_path is not None and backup_wav_path.is_file():
                                    os.replace(backup_wav_path, dest_wav_path)
                                else:
                                    dest_wav_path.unlink(missing_ok=True)
                                if prev_voice_raw is not None:
                                    atomic_write_text(proj_dir / "04_voice_manifest.json", prev_voice_raw)
                                else:
                                    (proj_dir / "04_voice_manifest.json").unlink(missing_ok=True)
                                if prev_script_raw is not None:
                                    atomic_write_text(proj_dir / "02_script_compiled.json", prev_script_raw)
                                else:
                                    (proj_dir / "02_script_compiled.json").unlink(missing_ok=True)
                                if prev_sb_raw is not None:
                                    atomic_write_text(proj_dir / "03_storyboard_compiled.json", prev_sb_raw)
                                else:
                                    (proj_dir / "03_storyboard_compiled.json").unlink(missing_ok=True)
                                raise
                            compiled_written = True
                            s4_committed = True
                        vcp = proj_dir / "audio" / ".voice_checkpoint.json"
                        if vcp.is_file() and not vcp.is_symlink():
                            try:
                                raw_vcp = json.loads(vcp.read_text(encoding="utf-8"))
                                if isinstance(raw_vcp, dict) and isinstance(raw_vcp.get("chapters"), dict):
                                    raw_vcp["chapters"][ch_target] = new_target_vc.model_dump(mode="json")
                                    atomic_write_json(vcp, raw_vcp)
                            except Exception:
                                pass
                    else:
                        atomic_write_json(proj_dir / "02_script_compiled.json", effective_script.model_dump(mode="json"))
                        atomic_write_json(proj_dir / "03_storyboard_compiled.json", effective_sb.model_dump(mode="json"))
                        compiled_written = True
                        voice_art = synthesize_voice_file(
                            proj_dir / "02_script_compiled.json",
                            provider_name=voice_provider,
                            voice_id=voice_id,
                            prod=prod,
                            max_cost_usd=rem_budget,
                            force=False,
                            out_dir=proj_dir,
                            provider_override=voice_provider_override,
                            cost_guard=cost_guard,
                            telemetry=telemetry,
                        )
                        s4_committed = True
                    # S4 committed durably: mark target chapter S5_ALIGN and S6_EXPORT DIRTY in job.json
                    # so any subsequent S5/S6a failure is guaranteed to self-heal on retry or cross-chapter retake.
                    ch_entry = job_state.chapters.get(ch_target) or ChapterHashState(chapter_id=ch_target)
                    ch_entry.audio_hash = new_target_sc.audio_hash
                    ch_entry.stage_status[StageName.S4_VOICE] = ArtifactStatus.CLEAN
                    ch_entry.stage_status[StageName.S5_ALIGN] = ArtifactStatus.DIRTY
                    ch_entry.stage_status[StageName.S6_EXPORT] = ArtifactStatus.DIRTY
                    job_state.chapters[ch_target] = ch_entry
                    _save_job_state(proj_dir, job_state)

                    executed_stages.append(StageName.S4_VOICE.value)
                    telemetry.record_stage_timing("s4_voice", int((time.monotonic() - t_s4) * 1000))
                    new_vc_by_id = {c.chapter_id: c for c in voice_art.chapters}
                    new_dur_ms = new_vc_by_id[ch_target].duration_ms
                    audio_dur_changed = (prev_audio_dur_ms is None) or (new_dur_ms != prev_audio_dur_ms)
                else:
                    atomic_write_json(proj_dir / "02_script_compiled.json", effective_script.model_dump(mode="json"))
                    atomic_write_json(proj_dir / "03_storyboard_compiled.json", effective_sb.model_dump(mode="json"))
                    compiled_written = True
                    skipped_stages.append(StageName.S4_VOICE.value)

                # Cross-stage staleness check for Stage 5 (covers post-S4-commit failures on retry or other chapters)
                cur_vc_by_id = {c.chapter_id: c for c in voice_art.chapters} if voice_art is not None else {}
                cur_sc_by_id = {c.chapter_id: c for c in effective_script.chapters}
                cur_sb_by_id = {c.chapter_id: c for c in effective_sb.chapters}
                prev_tl_by_id = {c.chapter_id: c for c in prev_timeline.chapters} if prev_timeline is not None else {}
                dirty_non_target_set = set(dirty_non_target_chapters)

                timeline_stale = (
                    prev_timeline is None
                    or prev_timeline.fps != fps
                    or not (proj_dir / "05_timeline_compiled.json").is_file()
                )
                if not timeline_stale:
                    for cid, sc_c in cur_sc_by_id.items():
                        tl_c = prev_tl_by_id.get(cid)
                        vc_c = cur_vc_by_id.get(cid)
                        if tl_c is None:
                            timeline_stale = True
                            break
                        if vc_c is not None and tl_c.chapter_audio_dur_ms != vc_c.duration_ms:
                            timeline_stale = True
                            break
                        if [b.beat_id for b in tl_c.beats] != [b.beat_id for b in sc_c.beats]:
                            timeline_stale = True
                            break
                        ch_st = job_state.chapters.get(cid)
                        if (
                            ch_st is not None
                            and cid not in dirty_non_target_set
                            and ch_st.stage_status.get(StageName.S5_ALIGN) == ArtifactStatus.DIRTY
                        ):
                            timeline_stale = True
                            break

                # 5. Stage 5 Align: run if audio_hash changed, primitive_min_dur_ms changed, OR timeline missing/stale
                need_align = audio_hash_changed or min_dur_changed or timeline_stale
                if min_dur_changed and not audio_hash_changed:
                    _invalidate_chapter_checkpoints(proj_dir, ch_target, clear_align=True)
                cur_timeline = prev_timeline
                if need_align:
                    t_s5 = time.monotonic()
                    rem_budget = (
                        max(0.0, max_cost_usd - cost_guard.spent_usd)
                        if max_cost_usd is not None
                        else None
                    )
                    cur_timeline = compile_timeline_file(
                        proj_dir / "02_script_compiled.json",
                        voice_manifest_path=proj_dir / "04_voice_manifest.json",
                        storyboard_compiled_path=proj_dir / "03_storyboard_compiled.json",
                        provider_name=aligner_provider,
                        api_url=aligner_url,
                        fps=fps,
                        max_cost_usd=rem_budget,
                        prod=prod,
                        force=False,  # per-chapter checkpoint preserves all other chapters!
                        out_dir=proj_dir,
                        provider_override=aligner_provider_override,
                        cost_guard=cost_guard,
                        telemetry=telemetry,
                    )
                    for cid in cur_sc_by_id:
                        if cid not in dirty_non_target_set:
                            c_ent = job_state.chapters.get(cid) or ChapterHashState(chapter_id=cid)
                            c_ent.stage_status[StageName.S5_ALIGN] = ArtifactStatus.CLEAN
                            job_state.chapters[cid] = c_ent
                    _save_job_state(proj_dir, job_state)
                    executed_stages.append(StageName.S5_ALIGN.value)
                    telemetry.record_stage_timing("s5_align", int((time.monotonic() - t_s5) * 1000))
                else:
                    skipped_stages.append(StageName.S5_ALIGN.value)

                # Cross-stage staleness check for Stage 6a Render (across all committed chapters)
                cur_tl_by_id = {c.chapter_id: c for c in cur_timeline.chapters} if cur_timeline is not None else {}
                render_stale = (
                    prev_render is None
                    or prev_render.fps != fps
                    or prev_render.scale != effective_scale
                    or not (proj_dir / "06_render_manifest.json").is_file()
                )
                if not render_stale:
                    for cid, sb_c in cur_sb_by_id.items():
                        rm_c = prev_rm_by_id.get(cid)
                        tl_c = cur_tl_by_id.get(cid)
                        if rm_c is None or rm_c.visual_hash != sb_c.visual_hash:
                            render_stale = True
                            break
                        if tl_c is not None:
                            expected_frames = sum(b.frame_count for b in tl_c.beats)
                            if rm_c.duration_ms != tl_c.chapter_slot_dur_ms or rm_c.frame_count != expected_frames:
                                render_stale = True
                                break
                        vid_p = proj_dir / rm_c.video_path
                        if not vid_p.is_file() or vid_p.is_symlink():
                            render_stale = True
                            break
                        ch_st = job_state.chapters.get(cid)
                        if (
                            ch_st is not None
                            and cid not in dirty_non_target_set
                            and ch_st.stage_status.get(StageName.S6_EXPORT) == ArtifactStatus.DIRTY
                        ):
                            render_stale = True
                            break

                # 6. Stage 6a Render: run if visual_hash, audio_hash, duration, or render manifest stale
                need_render = (
                    visual_hash_changed
                    or audio_hash_changed
                    or audio_dur_changed
                    or render_stale
                )
                if need_render:
                    t_s6a = time.monotonic()
                    compile_render_file(
                        proj_dir / "03_storyboard_compiled.json",
                        timeline_compiled_path=proj_dir / "05_timeline_compiled.json",
                        backend_name=render_stack,
                        encode_stub_mp4=encode_stub_mp4,
                        scale=effective_scale,
                        ai_label_enabled=True,
                        prod=prod,
                        allow_degraded=allow_degraded,
                        force=False,  # per-chapter checkpoint preserves all other chapters!
                        out_dir=proj_dir,
                        backend_override=render_backend_override,
                        telemetry=telemetry,
                    )
                    executed_stages.append("s6_render")
                    telemetry.record_stage_timing("s6_render", int((time.monotonic() - t_s6a) * 1000))
                else:
                    skipped_stages.append("s6_render")

                # 7. Stage 6b Global Final Mix & 6-item QA
                t_s6b = time.monotonic()
                exp_art, qa_rep = export_final_file(
                    proj_dir / "06_render_manifest.json",
                    timeline_compiled_path=proj_dir / "05_timeline_compiled.json",
                    voice_manifest_path=proj_dir / "04_voice_manifest.json",
                    hardsub=hardsub,
                    bgm_path=bgm_path,
                    bgm_gain_db=bgm_gain_db,
                    prod=prod,
                    allow_degraded=allow_degraded,
                    fail_on_qa=fail_on_qa,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    telemetry=telemetry,
                )
                executed_stages.append(StageName.S6_EXPORT.value)
                telemetry.record_stage_timing("s6_export", int((time.monotonic() - t_s6b) * 1000))
                warnings.extend(exp_art.warnings)

                # Update job.json state & telemetry.json
                _update_job_chapter_hashes(
                    job_state,
                    script_art=effective_script,
                    sb_art=effective_sb,
                    voice_art=voice_art,
                    dirty_chapters=set(dirty_non_target_chapters),
                    completed_stages=STAGE_ORDER,
                )
                job_state.status = JobStatus.COMPLETED if qa_rep.passed else JobStatus.FAILED
                _save_job_state(proj_dir, job_state)
                telemetry.record_event(
                    "retake_completed",
                    {
                        "target_chapter": ch_target,
                        "executed_stages": executed_stages,
                        "skipped_stages": skipped_stages,
                        "qa_passed": qa_rep.passed,
                    },
                )
                telemetry.save(proj_dir / "telemetry.json")

                return RetakeResult(
                    job_id=job_state.job_id,
                    job_dir=proj_dir,
                    target_chapter=ch_target,
                    audio_hash_changed=audio_hash_changed,
                    visual_hash_changed=visual_hash_changed,
                    audio_dur_changed=audio_dur_changed,
                    synced_storyboard=synced_storyboard,
                    dirty_stages=dirty_stages,
                    executed_stages=executed_stages,
                    skipped_stages=skipped_stages,
                    preserved_chapters=preserved_chapters,
                    dirty_non_target_chapters=dirty_non_target_chapters,
                    warnings=warnings,
                    qa_passed=qa_rep.passed,
                    final_mp4_path=proj_dir / exp_art.final_mp4_path,
                    elapsed_s=time.monotonic() - t0,
                )
            except Exception as exc:
                if compiled_written and not s4_committed:
                    try:
                        if prev_script_raw is not None:
                            atomic_write_text(proj_dir / "02_script_compiled.json", prev_script_raw)
                        else:
                            (proj_dir / "02_script_compiled.json").unlink(missing_ok=True)
                        if prev_sb_raw is not None:
                            atomic_write_text(proj_dir / "03_storyboard_compiled.json", prev_sb_raw)
                        else:
                            (proj_dir / "03_storyboard_compiled.json").unlink(missing_ok=True)
                    except Exception:
                        pass
                job_state.status = JobStatus.FAILED
                _save_job_state(proj_dir, job_state)
                telemetry.record_exception("retake_chapter", exc)
                telemetry.save(proj_dir / "telemetry.json")
                raise
    except JobLockTimeoutError as exc:
        raise PipelineError("PIPELINE_LOCK_FAILED", str(exc)) from exc
    except CostBudgetExceededError as exc:
        raise PipelineError("COST_BUDGET_EXCEEDED", str(exc)) from exc
    except (ValidationError, json.JSONDecodeError) as exc:
        raise PipelineError("PIPELINE_ARTIFACT_INVALID", f"Invalid or corrupt JSON/schema artifact: {exc}") from exc
    except _WRAPPED_STAGE_ERRORS as exc:
        raise PipelineError(getattr(exc, "code", None) or getattr(exc, "error_code", exc.__class__.__name__), getattr(exc, "message", str(exc))) from exc


# ---------------------------------------------------------------------------
# CLI subparsers (`knowflow run`, `knowflow retake`)
# ---------------------------------------------------------------------------


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        if args.demo:
            demo_scale = args.scale if args.scale is not None else 0.5
            demo_hardsub: Optional[bool] = False if args.no_hardsub else None
            res = run_demo(
                args.job_dir or "jobs/demo_science",
                fixture_dir=args.fixture_dir,
                prod=args.prod,
                hardsub=demo_hardsub,
                scale=demo_scale,
                bgm_path=args.bgm,
                bgm_gain_db=args.bgm_gain_db,
            )
        else:
            if not args.job_dir and not args.input:
                raise PipelineError(
                    "PIPELINE_MISSING_ARGS",
                    "Specify either --demo, <input.md>, or --job-dir <dir>.",
                )
            job_dir = args.job_dir or str(Path("jobs") / Path(args.input).stem)
            run_scale = args.scale if args.scale is not None else 1.0
            res = run_pipeline(
                job_dir,
                input_path=args.input,
                from_stage=args.from_stage,
                until_stage=args.until_stage,
                style_profile_dir=args.style_profile,
                prod=args.prod,
                allow_fast_beat=args.allow_fast_beat,
                allow_degraded=args.allow_degraded,
                voice_provider=args.voice_provider,
                voice_id=args.voice_id,
                aligner_provider=args.aligner_provider,
                aligner_url=args.aligner_url,
                render_stack=args.render_stack,
                scale=run_scale,
                fps=args.fps,
                hardsub=not args.no_hardsub,
                bgm_path=args.bgm,
                bgm_gain_db=args.bgm_gain_db,
                max_cost_usd=args.max_cost_usd,
                force=args.force,
                fail_on_qa=not args.no_fail_on_qa,
            )
    except PipelineError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error_code": exc.code, "message": exc.message}, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        if res.demo_mode and res.demo_replay_notice:
            print(res.demo_replay_notice)
        for w in res.warnings:
            if w.startswith("DEMO_HARDSUB_FALLBACK_NO_LIBASS"):
                print(f"NOTICE: {w}")
        print(
            f"Pipeline OK: job={res.job_id} dir={res.job_dir} "
            f"executed={res.executed_stages} qa_passed={res.qa_passed} ({res.elapsed_s:.2f}s)"
        )
    return 0


def _cmd_retake(args: argparse.Namespace) -> int:
    try:
        res = retake_chapter(
            args.job_dir,
            chapter_id=args.chapter,
            sync_storyboard=args.sync_storyboard,
            style_profile_dir=args.style_profile,
            prod=args.prod,
            allow_fast_beat=args.allow_fast_beat,
            allow_degraded=args.allow_degraded,
            voice_provider=args.voice_provider,
            voice_id=args.voice_id,
            aligner_provider=args.aligner_provider,
            aligner_url=args.aligner_url,
            render_stack=args.render_stack,
            scale=args.scale,
            fps=args.fps,
            hardsub=not args.no_hardsub,
            bgm_path=args.bgm,
            bgm_gain_db=args.bgm_gain_db,
            max_cost_usd=args.max_cost_usd,
            force=args.force,
            fail_on_qa=not args.no_fail_on_qa,
        )
    except PipelineError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error_code": exc.code, "message": exc.message}, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"Retake OK: job={res.job_id} chapter={res.target_chapter} "
            f"audio_changed={res.audio_hash_changed} visual_changed={res.visual_hash_changed} "
            f"executed={res.executed_stages} skipped={res.skipped_stages} "
            f"qa_passed={res.qa_passed} ({res.elapsed_s:.2f}s)"
        )
    return 0


def add_run_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("run", help="Run full KnowFlow pipeline or honest offline --demo")
    p.add_argument("input", nargs="?", default=None, help="Optional input Markdown path (01_source.md or 02_script.md)")
    p.add_argument("--demo", action="store_true", help="Run offline demo (S2–S4 replay + real S5/S6a/S6b execution)")
    p.add_argument("--fixture-dir", type=str, default=None, help="Override demo fixture directory")
    p.add_argument("--job-dir", type=str, default=None, help="Target job directory")
    p.add_argument("--from-stage", type=str, default="s2_script", help="Start stage (s2_script..s6_export)")
    p.add_argument("--until-stage", type=str, default="s6_export", help="End stage (s2_script..s6_export)")
    p.add_argument("--style-profile", type=str, default=None, help="Optional --style-profile directory")
    p.add_argument("--prod", action="store_true", help="Enable strict production gates")
    p.add_argument("--allow-fast-beat", action="store_true", help="Allow beats shorter than 3.5s")
    p.add_argument("--allow-degraded", action="store_true", help="Allow alignment_degraded export")
    p.add_argument("--voice-provider", choices=["fish_audio", "edge_tts"], default="fish_audio")
    p.add_argument("--voice-id", type=str, default="default")
    p.add_argument("--aligner-provider", choices=["qwen3_aligner", "synthetic_dev"], default="qwen3_aligner")
    p.add_argument("--aligner-url", type=str, default=None)
    p.add_argument("--render-stack", choices=["playwright-cdp", "stub_dev"], default="playwright-cdp")
    p.add_argument("--scale", type=float, default=None, help="Render scale (default 0.5 for --demo, 1.0 for normal run)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-hardsub", action="store_true", help="Export master without burned-in hardsubs")
    p.add_argument("--bgm", type=str, default=None, help="Optional BGM audio path")
    p.add_argument("--bgm-gain-db", type=float, default=-18.0)
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--force", action="store_true", help="Bypass per-chapter caches")
    p.add_argument("--no-fail-on-qa", action="store_true", help="Do not fail exit code on QA FAIL")
    p.add_argument("--json", action="store_true", help="Output structured JSON")
    p.set_defaults(func=_cmd_run)


def add_retake_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("retake", help="Dual-hash single-chapter retake with full-file syntax check")
    p.add_argument("--chapter", required=True, help="Target chapter ID (e.g. ch01)")
    p.add_argument("--job-dir", required=True, help="Target job directory")
    p.add_argument(
        "--sync-storyboard",
        action="store_true",
        help="Auto-prune orphan beats and scaffold newly added beats in 03_storyboard.yaml (comment-preserving)",
    )
    p.add_argument("--style-profile", type=str, default=None)
    p.add_argument("--prod", action="store_true")
    p.add_argument("--allow-fast-beat", action="store_true")
    p.add_argument("--allow-degraded", action="store_true")
    p.add_argument("--voice-provider", choices=["fish_audio", "edge_tts"], default="fish_audio")
    p.add_argument("--voice-id", type=str, default="default")
    p.add_argument("--aligner-provider", choices=["qwen3_aligner", "synthetic_dev"], default="qwen3_aligner")
    p.add_argument("--aligner-url", type=str, default=None)
    p.add_argument("--render-stack", choices=["playwright-cdp", "stub_dev"], default="playwright-cdp")
    p.add_argument("--scale", type=float, default=None, help="Render scale (defaults to existing 06_render_manifest.json scale, else 1.0)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-hardsub", action="store_true")
    p.add_argument("--bgm", type=str, default=None)
    p.add_argument("--bgm-gain-db", type=float, default=-18.0)
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--force", action="store_true", help="Force recompute target chapter only")
    p.add_argument("--no-fail-on-qa", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_retake)
