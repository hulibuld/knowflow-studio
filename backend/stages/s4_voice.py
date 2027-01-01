"""Stage 4: Chapter-level TTS synthesis, structured voice consent audit, and -3 dBTP / -18 LUFS pre-equalization."""

from __future__ import annotations

import argparse
import array
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.core.storage import atomic_write_bytes, atomic_write_json, canonical_json_hash, sha256_file
from backend.core.telemetry import CostGuard, TelemetryRecorder
from backend.providers.tts.fish_audio import MAX_REF_AUDIO_BYTES
from backend.providers.tts import (
    DEFAULT_FISH_API_URL,
    DEFAULT_FISH_MODEL,
    EdgeTtsAdapter,
    FishAudioAdapter,
    TtsError,
    TtsProvider,
)
from backend.providers.tts.base import PronStrategy
from backend.schemas.common import (
    AssetLicenseType,
    AssetManifest,
    AssetManifestEntry,
    VoiceConsentRecord,
)
from backend.schemas.script import ScriptCompiledArtifact

TARGET_LUFS = -18.0
TARGET_TP_DBTP = -3.0
HARD_TP_CEILING_DBTP = -1.0
TARGET_LRA = 11.0
TARGET_SAMPLE_RATE = 48000
TARGET_CHANNELS = 1
SILENT_LUFS_FLOOR = -70.0
MIN_DURATION_MS = 100
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class VoiceStageError(RuntimeError):
    """Structured Stage 4 failure error."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


class AudioQCResult(BaseModel):
    """Per-chapter audio QC & FFmpeg two-pass loudnorm verification record."""

    model_config = ConfigDict(extra="forbid")

    duration_ms: int = Field(..., ge=MIN_DURATION_MS)
    sample_rate_hz: int = Field(..., ge=8000)
    channels: int = Field(..., ge=1, le=2)
    peak_dbfs: float = Field(..., allow_inf_nan=False)
    input_i_lufs: float = Field(..., allow_inf_nan=False)
    input_tp_dbtp: float = Field(..., allow_inf_nan=False)
    measured_i_lufs: float = Field(..., allow_inf_nan=False)
    measured_tp_dbtp: float = Field(..., allow_inf_nan=False)
    target_i_lufs: float = Field(default=TARGET_LUFS, allow_inf_nan=False)
    target_tp_dbtp: float = Field(default=TARGET_TP_DBTP, allow_inf_nan=False)
    loudnorm_mode: Literal["linear", "dynamic"] = "linear"
    warnings: List[str] = Field(default_factory=list)


class ChapterVoiceArtifact(BaseModel):
    """Per-chapter output entry in `04_voice_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    audio_hash: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    pron_strategy: PronStrategy
    voice_fingerprint: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    wav_path: str = Field(..., min_length=1)
    wav_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    duration_ms: int = Field(..., ge=MIN_DURATION_MS)
    qc: AudioQCResult
    cache_hit: bool = False
    cost_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    warnings: List[str] = Field(default_factory=list)


class VoiceManifestArtifact(BaseModel):
    """Root schema for `04_voice_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    script_source_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    provider: str = Field(..., min_length=1)
    prod_mode: bool = False
    voice_consent: Optional[VoiceConsentRecord] = None
    chapters: List[ChapterVoiceArtifact] = Field(..., min_length=1)
    total_duration_ms: int = Field(..., ge=MIN_DURATION_MS)
    total_cost_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    warnings: List[str] = Field(default_factory=list)


def _extract_last_json_object(stderr_text: str) -> Dict[str, Any]:
    """Extract the final JSON object emitted by FFmpeg `loudnorm=print_format=json`."""
    decoder = json.JSONDecoder()
    last_obj: Optional[Dict[str, Any]] = None
    idx = 0
    n = len(stderr_text)
    while idx < n:
        brace = stderr_text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(stderr_text, brace)
            if isinstance(obj, dict):
                last_obj = obj
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    if last_obj is None:
        raise VoiceStageError(
            "LOUDNORM_PARSE_FAILED",
            "Could not parse JSON stats from FFmpeg loudnorm output.",
        )
    return last_obj


def _parse_loudnorm_float(stats: Dict[str, Any], key: str) -> float:
    raw = stats.get(key)
    if raw is None:
        raise VoiceStageError("LOUDNORM_PARSE_FAILED", f"Missing key {key!r} in loudnorm JSON.")
    s = str(raw).strip().lower()
    if s in ("-inf", "inf", "+inf", "nan"):
        return float(s)
    try:
        return float(s)
    except ValueError as exc:
        raise VoiceStageError(
            "LOUDNORM_PARSE_FAILED",
            f"Non-numeric loudnorm value for {key!r}: {raw!r}",
        ) from exc


def inspect_wav_pcm16(wav_path: Path) -> Tuple[int, int, int, float]:
    """Inspect a PCM-16 WAV file and return `(duration_ms, sample_rate, channels, peak_dbfs)`."""
    if not wav_path.is_file():
        raise VoiceStageError("AUDIO_QC_MISSING", f"Output WAV file missing: {wav_path.name}")
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            if channels < 1 or framerate <= 0 or nframes <= 0:
                raise VoiceStageError(
                    "AUDIO_QC_EMPTY",
                    f"Output WAV has invalid geometry: ch={channels}, sr={framerate}, frames={nframes}",
                )
            if sampwidth != 2:
                raise VoiceStageError(
                    "AUDIO_QC_FORMAT",
                    f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}",
                )
            duration_ms = int(round((nframes / float(framerate)) * 1000.0))
            if duration_ms < MIN_DURATION_MS:
                raise VoiceStageError(
                    "AUDIO_QC_TOO_SHORT",
                    f"Output WAV duration {duration_ms}ms < minimum {MIN_DURATION_MS}ms.",
                )

            max_abs = 0
            chunk_frames = 65536
            while True:
                raw = wf.readframes(chunk_frames)
                if not raw:
                    break
                samples = array.array("h")
                samples.frombytes(raw)
                if sys.byteorder != "little":
                    samples.byteswap()
                if samples:
                    lo = min(samples)
                    hi = max(samples)
                    cur = max(abs(lo), abs(hi))
                    if cur > max_abs:
                        max_abs = cur
    except VoiceStageError:
        raise
    except Exception as exc:
        raise VoiceStageError("AUDIO_QC_CORRUPT", f"Failed to read WAV {wav_path.name}: {exc}") from exc

    if max_abs <= 0:
        raise VoiceStageError(
            "AUDIO_QC_SILENT",
            f"Output WAV {wav_path.name} is completely silent (all-zero PCM samples).",
        )
    peak_dbfs = 20.0 * math.log10(max_abs / 32768.0)
    return duration_ms, framerate, channels, round(peak_dbfs, 3)


def pre_equalize_chapter_audio(
    raw_audio_bytes: bytes,
    output_wav_path: Path,
    *,
    input_format: str = "wav",
    ffmpeg_bin: Optional[str] = None,
    target_lufs: float = TARGET_LUFS,
    target_tp: float = TARGET_TP_DBTP,
    target_lra: float = TARGET_LRA,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = TARGET_CHANNELS,
    strict_linear: bool = False,
    prod: bool = False,
    timeout_s: float = 120.0,
) -> AudioQCResult:
    """Two-pass FFmpeg loudnorm pre-equalization (-18 LUFS / -3 dBTP, 48 kHz PCM-16 WAV) + audio QC."""
    if not raw_audio_bytes:
        raise VoiceStageError("AUDIO_QC_EMPTY", "Raw TTS audio bytes are empty.")

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        raise VoiceStageError(
            "FFMPEG_MISSING",
            "FFmpeg executable not found in PATH. Install FFmpeg with loudnorm filter.",
        )

    ext = "mp3" if input_format.lower() == "mp3" else "wav"
    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="knowflow_s4_norm_") as td:
        td_path = Path(td)
        in_file = td_path / f"raw_in.{ext}"
        in_file.write_bytes(raw_audio_bytes)

        # Pass 1: Measure loudness & true peak
        p1_filter = f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:print_format=json"
        cmd_p1 = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(in_file),
            "-af",
            p1_filter,
            "-f",
            "null",
            "-",
        ]
        try:
            proc1 = subprocess.run(
                cmd_p1,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise VoiceStageError("FFMPEG_TIMEOUT", f"FFmpeg pass 1 timed out after {timeout_s}s.") from exc

        if proc1.returncode != 0:
            snippet = (proc1.stderr or "")[-400:].strip()
            raise VoiceStageError(
                "FFMPEG_PASS1_FAILED",
                f"FFmpeg loudnorm pass 1 failed (rc={proc1.returncode}): {snippet}",
            )

        p1_stats = _extract_last_json_object(proc1.stderr or "")
        in_i = _parse_loudnorm_float(p1_stats, "input_i")
        in_tp = _parse_loudnorm_float(p1_stats, "input_tp")
        in_lra = _parse_loudnorm_float(p1_stats, "input_lra")
        in_thresh = _parse_loudnorm_float(p1_stats, "input_thresh")
        target_offset = _parse_loudnorm_float(p1_stats, "target_offset")

        # Fail-closed guard against -inf / silent / degenerate inputs
        if not math.isfinite(in_i) or in_i <= SILENT_LUFS_FLOOR or not math.isfinite(in_tp):
            raise VoiceStageError(
                "AUDIO_QC_SILENT",
                f"Input audio is silent or unmeasurable (input_i={in_i}, input_tp={in_tp}).",
            )
        if not all(math.isfinite(v) for v in (in_lra, in_thresh, target_offset)):
            raise VoiceStageError(
                "AUDIO_QC_SILENT",
                f"Input audio produced non-finite loudnorm metrics: lra={in_lra}, thresh={in_thresh}, offset={target_offset}.",
            )

        # Pass 2: Two-pass linear loudnorm -> 48kHz PCM-16 WAV
        tmp_out = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}.wav"
        p2_filter = (
            f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}"
            f":measured_I={in_i}:measured_TP={in_tp}:measured_LRA={in_lra}"
            f":measured_thresh={in_thresh}:offset={target_offset}"
            f":linear=true:print_format=json"
        )
        cmd_p2 = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(in_file),
            "-af",
            p2_filter,
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            "pcm_s16le",
            str(tmp_out),
        ]
        try:
            proc2 = subprocess.run(
                cmd_p2,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc2.returncode != 0 or not tmp_out.is_file():
                snippet = (proc2.stderr or "")[-400:].strip()
                raise VoiceStageError(
                    "FFMPEG_PASS2_FAILED",
                    f"FFmpeg loudnorm pass 2 failed (rc={proc2.returncode}): {snippet}",
                )

            p2_stats = _extract_last_json_object(proc2.stderr or "")
            out_i = _parse_loudnorm_float(p2_stats, "output_i")
            out_tp = _parse_loudnorm_float(p2_stats, "output_tp")
            norm_type_raw = str(p2_stats.get("normalization_type", "linear")).strip().lower()
            loudnorm_mode: Literal["linear", "dynamic"] = (
                "dynamic" if norm_type_raw == "dynamic" else "linear"
            )

            if not math.isfinite(out_i) or not math.isfinite(out_tp) or out_i <= SILENT_LUFS_FLOOR:
                raise VoiceStageError(
                    "AUDIO_QC_SILENT",
                    f"Normalized audio is silent/non-finite (output_i={out_i}, output_tp={out_tp}).",
                )

            warnings: List[str] = []
            if loudnorm_mode == "dynamic":
                msg = (
                    f"LOUDNORM_DYNAMIC_FALLBACK_WARN: FFmpeg fell back to dynamic loudnorm "
                    f"(input_i={in_i}, output_i={out_i}, output_tp={out_tp})"
                )
                if strict_linear:
                    raise VoiceStageError("LOUDNORM_DYNAMIC_FALLBACK", msg)
                warnings.append(msg)

            if out_tp > HARD_TP_CEILING_DBTP or (prod and out_tp > target_tp + 0.5):
                raise VoiceStageError(
                    "AUDIO_QC_TRUE_PEAK_EXCEEDED",
                    f"Normalized true peak {out_tp} dBTP exceeds allowed ceiling "
                    f"(target={target_tp} dBTP, prod={prod}, hard_ceiling={HARD_TP_CEILING_DBTP} dBTP).",
                )
            if out_tp > target_tp + 0.5:
                warnings.append(
                    f"AUDIO_QC_TRUE_PEAK_DRIFT_WARN: output_tp={out_tp} dBTP > target {target_tp} dBTP (+0.5 tolerance)"
                )

            duration_ms, sr_actual, ch_actual, peak_dbfs = inspect_wav_pcm16(tmp_out)
            if sr_actual != sample_rate or ch_actual != channels:
                raise VoiceStageError(
                    "AUDIO_QC_FORMAT",
                    f"Expected {sample_rate}Hz/{channels}ch WAV, got {sr_actual}Hz/{ch_actual}ch.",
                )

            os.replace(tmp_out, out_path)
            return AudioQCResult(
                duration_ms=duration_ms,
                sample_rate_hz=sr_actual,
                channels=ch_actual,
                peak_dbfs=peak_dbfs,
                input_i_lufs=round(in_i, 2),
                input_tp_dbtp=round(in_tp, 2),
                measured_i_lufs=round(out_i, 2),
                measured_tp_dbtp=round(out_tp, 2),
                target_i_lufs=target_lufs,
                target_tp_dbtp=target_tp,
                loudnorm_mode=loudnorm_mode,
                warnings=warnings,
            )
        except BaseException:
            try:
                if tmp_out.exists():
                    tmp_out.unlink()
            except OSError:
                pass
            raise


def enforce_and_persist_voice_consent(
    *,
    job_id: str,
    project_dir: Path,
    voice_id: str,
    custom_voice: bool,
    ref_audio_path: Optional[Path],
    confirm_voice_consent: bool,
    speaker: Optional[str],
    consent_proof_path: Optional[Path] = None,
    consent_proof_sha256: Optional[str] = None,
    consent_version: str = "1.0",
) -> Optional[VoiceConsentRecord]:
    """Enforce `--confirm-voice-consent` gate for custom/cloned voices and persist to `asset_manifest.json`."""
    requires_consent = bool(custom_voice or ref_audio_path is not None)
    if not requires_consent and not confirm_voice_consent:
        return None

    if requires_consent and not confirm_voice_consent:
        raise VoiceStageError(
            "VOICE_CONSENT_REQUIRED",
            "Custom voice / --ref-audio requires explicit --confirm-voice-consent with speaker and proof.",
        )

    clean_voice_id = (voice_id or "").strip()
    if not clean_voice_id and ref_audio_path is not None:
        clean_voice_id = "ref_audio_clone"
    if not clean_voice_id:
        raise VoiceStageError(
            "VOICE_CONSENT_INVALID",
            "voice_id must be non-empty when recording voice consent.",
        )
    if _CONTROL_CHAR_RE.search(clean_voice_id):
        raise VoiceStageError("VOICE_CONSENT_INVALID", "voice_id contains control characters.")

    clean_speaker = (speaker or "").strip()
    if not clean_speaker:
        raise VoiceStageError(
            "VOICE_CONSENT_SPEAKER_REQUIRED",
            "--voice-speaker is required when --confirm-voice-consent is specified.",
        )
    if _CONTROL_CHAR_RE.search(clean_speaker):
        raise VoiceStageError("VOICE_CONSENT_INVALID", "speaker contains control characters.")

    proof_hash: Optional[str] = None
    if consent_proof_path is not None:
        p = Path(consent_proof_path)
        if not p.is_file():
            raise VoiceStageError(
                "VOICE_CONSENT_PROOF_MISSING",
                f"Consent proof file not found: {p.name}",
            )
        proof_hash = sha256_file(p)
    elif consent_proof_sha256 is not None:
        cand = consent_proof_sha256.strip().lower()
        if not _SHA256_RE.match(cand):
            raise VoiceStageError(
                "VOICE_CONSENT_PROOF_INVALID",
                "consent_proof_sha256 must be a valid 64-character lowercase hex SHA-256.",
            )
        proof_hash = cand
    elif ref_audio_path is not None:
        p = Path(ref_audio_path)
        if not p.is_file():
            raise VoiceStageError(
                "TTS_REF_AUDIO_MISSING",
                f"Reference audio file not found: {p.name}",
            )
        proof_hash = sha256_file(p)
    else:
        raise VoiceStageError(
            "VOICE_CONSENT_PROOF_REQUIRED",
            "Provide --consent-proof <file>, --consent-proof-sha256 <hex>, or --ref-audio <file> to bind proof_ref_sha256.",
        )

    raw_version = "1.0" if consent_version is None else str(consent_version)
    if _CONTROL_CHAR_RE.search(raw_version):
        raise VoiceStageError("VOICE_CONSENT_INVALID", "consent_version contains control characters.")
    clean_version = raw_version.strip() or "1.0"

    record = VoiceConsentRecord(
        voice_id=clean_voice_id,
        speaker=clean_speaker,
        confirmed_at=datetime.now(timezone.utc),
        consent_version=clean_version,
        proof_ref_sha256=proof_hash,
    )

    manifest_path = project_dir / "asset_manifest.json"
    if manifest_path.is_file():
        try:
            raw_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = AssetManifest.model_validate(raw_m)
        except Exception as exc:
            raise VoiceStageError(
                "ASSET_MANIFEST_CORRUPT",
                f"Existing asset_manifest.json is invalid: {exc}",
            ) from exc
    else:
        manifest = AssetManifest(job_id=job_id)

    manifest.voice_consent = record

    # Track ref_audio inside asset_manifest.json; copy external files into project_dir/assets/ so path is real
    if ref_audio_path is not None:
        resolved_ref = Path(ref_audio_path).resolve()
        resolved_proj = project_dir.resolve()
        if not resolved_ref.is_file():
            raise VoiceStageError(
                "TTS_REF_AUDIO_MISSING",
                f"Reference audio file not found: {Path(ref_audio_path).name}",
            )
        ref_size = resolved_ref.stat().st_size
        if ref_size <= 0:
            raise VoiceStageError(
                "TTS_REF_AUDIO_EMPTY",
                f"Reference audio file is empty: {resolved_ref.name}",
            )
        if ref_size > MAX_REF_AUDIO_BYTES:
            raise VoiceStageError(
                "TTS_REF_AUDIO_TOO_LARGE",
                f"Reference audio exceeds {MAX_REF_AUDIO_BYTES} bytes cap: {resolved_ref.name}",
            )
        ref_sha = sha256_file(resolved_ref)
        try:
            rel_ref = resolved_ref.relative_to(resolved_proj).as_posix()
        except ValueError:
            suffix = resolved_ref.suffix.lower()
            if not re.match(r"^\.[a-z0-9]{1,8}$", suffix):
                suffix = ".wav"
            copied_rel = f"assets/voice_ref_{ref_sha[:12]}{suffix}"
            copied_abs = resolved_proj / copied_rel
            project_dir.mkdir(parents=True, exist_ok=True)
            if not copied_abs.is_file() or sha256_file(copied_abs) != ref_sha:
                atomic_write_bytes(copied_abs, resolved_ref.read_bytes())
            rel_ref = copied_rel
        ref_asset_id = "voice_ref_audio"
        new_entry = AssetManifestEntry(
            asset_id=ref_asset_id,
            kind="ref_audio",
            path=rel_ref,
            license=AssetLicenseType.USER_OWNED,
            sha256=ref_sha,
            source_note=f"Voice consent confirmed for speaker={clean_speaker}",
        )
        manifest.assets = [a for a in manifest.assets if a.asset_id != ref_asset_id]
        manifest.assets.append(new_entry)

    project_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(manifest_path, manifest.model_dump(mode="json"))
    return record


VOICE_CHECKPOINT_REL = "audio/.voice_checkpoint.json"


def _load_checkpoint_chapters(checkpoint_path: Path, *, project_dir: Path) -> Dict[str, ChapterVoiceArtifact]:
    """Load per-chapter incremental checkpoints from `audio/.voice_checkpoint.json` (fail-safe)."""
    if checkpoint_path.is_symlink() or checkpoint_path.parent.is_symlink() or not checkpoint_path.is_file():
        return {}
    proj_abs = project_dir.resolve()
    try:
        resolved_cp = checkpoint_path.resolve()
    except OSError:
        return {}
    if proj_abs not in resolved_cp.parents:
        return {}
    try:
        raw = json.loads(resolved_cp.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    raw_chapters = raw.get("chapters")
    if not isinstance(raw_chapters, dict):
        return {}
    loaded: Dict[str, ChapterVoiceArtifact] = {}
    for ch_id, entry in raw_chapters.items():
        if not isinstance(ch_id, str) or not isinstance(entry, dict):
            continue
        try:
            parsed = ChapterVoiceArtifact.model_validate(entry)
            if parsed.chapter_id == ch_id:
                loaded[ch_id] = parsed
        except Exception:
            continue
    return loaded


def _persist_checkpoint(
    checkpoint_path: Path,
    *,
    project_dir: Path,
    job_id: str,
    chapters_by_id: Dict[str, ChapterVoiceArtifact],
) -> None:
    """Atomically write per-chapter checkpoint so interrupted multi-chapter runs resume with zero re-billing."""
    if checkpoint_path.is_symlink() or checkpoint_path.parent.is_symlink():
        raise VoiceStageError(
            "VOICE_CHECKPOINT_SYMLINK",
            f"Refusing to write checkpoint through symlink: {checkpoint_path.name}",
        )
    proj_abs = project_dir.resolve()
    resolved_cp = checkpoint_path.resolve()
    if proj_abs not in resolved_cp.parents:
        raise VoiceStageError(
            "VOICE_CHECKPOINT_SYMLINK",
            f"Refusing to write checkpoint outside project_dir: {checkpoint_path.name}",
        )
    payload = {
        "schema_version": "1.0",
        "job_id": job_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "chapters": {
            ch_id: ch.model_dump(mode="json")
            for ch_id, ch in chapters_by_id.items()
        },
    }
    atomic_write_json(checkpoint_path, payload)


def _load_existing_voice_candidates(
    manifest_path: Path,
    *,
    checkpoint_path: Optional[Path] = None,
    project_dir: Optional[Path] = None,
) -> Dict[str, List[ChapterVoiceArtifact]]:
    """Return ordered cache candidates per chapter (manifest entry first, then checkpoint entry)."""
    candidates: Dict[str, List[ChapterVoiceArtifact]] = {}
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            parsed = VoiceManifestArtifact.model_validate(raw)
            for ch in parsed.chapters:
                candidates.setdefault(ch.chapter_id, []).append(ch)
        except Exception:
            pass
    if checkpoint_path is not None and project_dir is not None:
        cp_chapters = _load_checkpoint_chapters(checkpoint_path, project_dir=project_dir)
        for ch_id, ch in cp_chapters.items():
            candidates.setdefault(ch_id, []).append(ch)
    return candidates


def _load_existing_voice_manifest(
    manifest_path: Path,
    *,
    checkpoint_path: Optional[Path] = None,
    project_dir: Optional[Path] = None,
) -> Dict[str, ChapterVoiceArtifact]:
    """Back-compat helper returning preferred cached entry per chapter (manifest preferred over checkpoint)."""
    candidates = _load_existing_voice_candidates(
        manifest_path,
        checkpoint_path=checkpoint_path,
        project_dir=project_dir,
    )
    return {ch_id: entries[0] for ch_id, entries in candidates.items() if entries}


def _compute_voice_fingerprint(
    *,
    provider_name: str,
    model: str,
    voice_id: str,
    ref_audio_path: Optional[Path],
    ref_text: Optional[str],
    rate: Optional[str] = None,
) -> str:
    ref_sha = (
        sha256_file(ref_audio_path)
        if ref_audio_path is not None and Path(ref_audio_path).is_file()
        else None
    )
    return canonical_json_hash(
        {
            "provider": provider_name,
            "model": model,
            "voice_id": voice_id,
            "ref_audio_sha256": ref_sha,
            "ref_text": (ref_text or "").strip(),
            "rate": (rate or "").strip() if rate is not None else "",
        }
    )


def _is_chapter_cache_valid(
    cached: Optional[ChapterVoiceArtifact],
    *,
    project_dir: Path,
    expected_audio_hash: str,
    expected_provider: str,
    expected_model: str,
    expected_pron_strategy: PronStrategy,
    expected_voice_fingerprint: str,
    strict_linear: bool = False,
    prod: bool = False,
) -> bool:
    if cached is None:
        return False
    if cached.audio_hash != expected_audio_hash:
        return False
    if cached.provider != expected_provider:
        return False
    if cached.model != expected_model:
        return False
    if cached.pron_strategy != expected_pron_strategy:
        return False
    if cached.voice_fingerprint != expected_voice_fingerprint:
        return False
    if strict_linear and cached.qc.loudnorm_mode != "linear":
        return False
    if cached.qc.measured_tp_dbtp > HARD_TP_CEILING_DBTP:
        return False
    if prod and cached.qc.measured_tp_dbtp > cached.qc.target_tp_dbtp + 0.5:
        return False
    wav_abs = (project_dir / cached.wav_path).resolve()
    proj_abs = project_dir.resolve()
    if proj_abs not in wav_abs.parents:
        return False
    if not wav_abs.is_file():
        return False
    return sha256_file(wav_abs) == cached.wav_sha256


def synthesize_voice_stage(
    script_artifact: ScriptCompiledArtifact,
    *,
    project_dir: Path,
    provider: TtsProvider,
    voice_id: str,
    prod: bool = False,
    pron_strategy: Optional[PronStrategy] = None,
    custom_voice: bool = False,
    ref_audio_path: Optional[Path] = None,
    ref_text: Optional[str] = None,
    confirm_voice_consent: bool = False,
    voice_speaker: Optional[str] = None,
    consent_proof_path: Optional[Path] = None,
    consent_proof_sha256: Optional[str] = None,
    force: bool = False,
    strict_linear: bool = False,
    ffmpeg_bin: Optional[str] = None,
    pre_equalize_fn: Optional[Callable[..., AudioQCResult]] = None,
    telemetry: Optional[TelemetryRecorder] = None,
) -> VoiceManifestArtifact:
    """Run Stage 4 chapter-level TTS + voice consent audit + -3 dBTP/-18 LUFS pre-equalization."""
    t0 = time.monotonic()
    proj_dir = Path(project_dir)

    # 1. Fail-fast provider & capability checks BEFORE touching consent or creating directories
    if prod and provider.name == "edge_tts":
        raise TtsError(
            "EDGE_TTS_FORBIDDEN_IN_PROD",
            "EdgeTtsAdapter is strictly dev-only and forbidden when --prod is enabled.",
        )
    if provider.name == "edge_tts" and (ref_audio_path is not None or custom_voice):
        raise TtsError(
            "EDGE_TTS_NO_VOICE_CLONING",
            "EdgeTtsAdapter does not support custom voice or --ref-audio voice cloning.",
        )

    effective_strategy: PronStrategy
    if provider.name == "edge_tts":
        effective_strategy = "none"
    else:
        effective_strategy = pron_strategy or getattr(provider, "default_pron_strategy", "phoneme")
        if provider.name == "fish_audio":
            if effective_strategy not in ("phoneme", "homophone"):
                raise TtsError(
                    "TTS_INVALID_PRON_STRATEGY",
                    f"Unsupported pron_strategy for fish_audio: {effective_strategy!r}",
                )
            if not (getattr(provider, "api_key", "") or "").strip():
                raise TtsError(
                    "TTS_API_KEY_MISSING",
                    "FISH_API_KEY is required for FishAudioAdapter.",
                )
            if not (voice_id or "").strip() and ref_audio_path is None:
                raise TtsError(
                    "TTS_VOICE_ID_REQUIRED",
                    "FishAudioAdapter requires either a non-empty --voice-id or --ref-audio.",
                )

    # 2. Structured voice consent gate (persists asset_manifest.json only after all consent & ref_audio checks pass)
    consent_record = enforce_and_persist_voice_consent(
        job_id=script_artifact.job_id,
        project_dir=proj_dir,
        voice_id=voice_id,
        custom_voice=custom_voice,
        ref_audio_path=ref_audio_path,
        confirm_voice_consent=confirm_voice_consent,
        speaker=voice_speaker,
        consent_proof_path=consent_proof_path,
        consent_proof_sha256=consent_proof_sha256,
    )

    proj_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = proj_dir / "audio"
    if audio_dir.is_symlink():
        raise VoiceStageError(
            "AUDIO_DIR_SYMLINK_ESCAPE",
            f"Refusing to write audio through symlink directory: {audio_dir}",
        )
    proj_resolved = proj_dir.resolve()
    if audio_dir.exists() and proj_resolved not in audio_dir.resolve().parents:
        raise VoiceStageError(
            "AUDIO_DIR_SYMLINK_ESCAPE",
            f"Audio directory escapes project_dir: {audio_dir}",
        )
    audio_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = proj_dir / "04_voice_manifest.json"
    checkpoint_path = proj_dir / VOICE_CHECKPOINT_REL
    cached_candidates_by_chapter = (
        {}
        if force
        else _load_existing_voice_candidates(
            manifest_path,
            checkpoint_path=checkpoint_path,
            project_dir=proj_dir,
        )
    )

    expected_model = str(getattr(provider, "model", "edge-tts-dev" if provider.name == "edge_tts" else DEFAULT_FISH_MODEL))
    effective_voice_id = (
        (voice_id or "").strip()
        or (getattr(provider, "default_voice", "") if provider.name == "edge_tts" else "")
        or ("ref_audio_clone" if ref_audio_path is not None else "")
    )
    provider_rate = getattr(provider, "rate", None)
    expected_voice_fp = _compute_voice_fingerprint(
        provider_name=provider.name,
        model=expected_model,
        voice_id=effective_voice_id,
        ref_audio_path=ref_audio_path,
        ref_text=ref_text,
        rate=provider_rate,
    )

    eq_fn = pre_equalize_fn or pre_equalize_chapter_audio
    eq_accepts_prod = False
    try:
        eq_sig = inspect.signature(eq_fn)
        eq_accepts_prod = "prod" in eq_sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in eq_sig.parameters.values()
        )
    except (TypeError, ValueError):
        eq_accepts_prod = False

    chapter_results: List[ChapterVoiceArtifact] = []
    # Pre-populate checkpoint_chapters with still-valid chapters from prior runs so editing ch01
    # and interrupting mid-run never wipes out already-paid downstream chapters (e.g. ch02).
    checkpoint_chapters: Dict[str, ChapterVoiceArtifact] = {}
    if not force:
        for ch in script_artifact.chapters:
            for cand in cached_candidates_by_chapter.get(ch.chapter_id, ()):
                if _is_chapter_cache_valid(
                    cand,
                    project_dir=proj_dir,
                    expected_audio_hash=ch.audio_hash,
                    expected_provider=provider.name,
                    expected_model=expected_model,
                    expected_pron_strategy=effective_strategy,
                    expected_voice_fingerprint=expected_voice_fp,
                    strict_linear=strict_linear,
                    prod=prod,
                ):
                    checkpoint_chapters[ch.chapter_id] = cand
                    break

    all_warnings: List[str] = []
    total_cost = 0.0

    for ch in script_artifact.chapters:
        matched_cached: Optional[ChapterVoiceArtifact] = None
        for cand in cached_candidates_by_chapter.get(ch.chapter_id, ()):
            if _is_chapter_cache_valid(
                cand,
                project_dir=proj_dir,
                expected_audio_hash=ch.audio_hash,
                expected_provider=provider.name,
                expected_model=expected_model,
                expected_pron_strategy=effective_strategy,
                expected_voice_fingerprint=expected_voice_fp,
                strict_linear=strict_linear,
                prod=prod,
            ):
                matched_cached = cand
                break

        if matched_cached is not None:
            reused = matched_cached.model_copy(update={"cache_hit": True, "cost_usd": 0.0})
            chapter_results.append(reused)
            checkpoint_chapters[ch.chapter_id] = reused
            all_warnings.extend(reused.warnings)
            if telemetry is not None:
                telemetry.record_event(
                    "s4_chapter_cache_hit",
                    {"chapter_id": ch.chapter_id, "audio_hash": ch.audio_hash},
                )
            continue

        wav_rel = f"audio/{ch.chapter_id}.wav"
        wav_abs = proj_dir / wav_rel
        if wav_abs.is_symlink() or proj_dir.resolve() not in wav_abs.resolve().parents:
            raise VoiceStageError(
                "AUDIO_WAV_SYMLINK_ESCAPE",
                f"Refusing to write chapter WAV through symlink or outside project_dir: {wav_rel}",
            )

        tts_res = provider.synthesize_chapter(
            ch,
            voice_id=voice_id,
            prod=prod,
            pron_strategy=effective_strategy,
            ref_audio_path=ref_audio_path,
            ref_text=ref_text,
        )
        eq_kwargs: Dict[str, Any] = {
            "input_format": tts_res.audio_format,
            "ffmpeg_bin": ffmpeg_bin,
            "strict_linear": strict_linear,
        }
        if eq_accepts_prod:
            eq_kwargs["prod"] = prod
        qc = eq_fn(
            tts_res.audio_bytes,
            wav_abs,
            **eq_kwargs,
        )
        wav_sha = sha256_file(wav_abs)

        ch_warnings = list(tts_res.warnings) + list(qc.warnings)
        all_warnings.extend(ch_warnings)
        total_cost += tts_res.cost_usd
        if (
            telemetry is not None
            and telemetry.cost_guard is not None
            and tts_res.cost_usd > 0
            and getattr(provider, "cost_guard", None) is not telemetry.cost_guard
        ):
            telemetry.cost_guard.record_actual(
                category="tts",
                operation=f"tts_{ch.chapter_id}",
                provider=tts_res.provider,
                model=voice_id or "default",
                actual_usd=tts_res.cost_usd,
                unit_type="chapters",
            )

        if telemetry is not None:
            for w in ch_warnings:
                telemetry.record_warning(w)
            telemetry.record_event(
                "s4_chapter_synthesized",
                {
                    "chapter_id": ch.chapter_id,
                    "provider": tts_res.provider,
                    "duration_ms": qc.duration_ms,
                    "loudnorm_mode": qc.loudnorm_mode,
                    "measured_i_lufs": qc.measured_i_lufs,
                    "measured_tp_dbtp": qc.measured_tp_dbtp,
                },
            )

        ch_artifact = ChapterVoiceArtifact(
            chapter_id=ch.chapter_id,
            audio_hash=ch.audio_hash,
            provider=tts_res.provider,
            model=tts_res.model,
            pron_strategy=tts_res.pron_strategy_used,
            voice_fingerprint=_compute_voice_fingerprint(
                provider_name=tts_res.provider,
                model=tts_res.model,
                voice_id=tts_res.voice_id,
                ref_audio_path=ref_audio_path,
                ref_text=ref_text,
                rate=provider_rate,
            ),
            wav_path=wav_rel,
            wav_sha256=wav_sha,
            duration_ms=qc.duration_ms,
            qc=qc,
            cache_hit=False,
            cost_usd=round(tts_res.cost_usd, 6),
            warnings=ch_warnings,
        )
        chapter_results.append(ch_artifact)
        checkpoint_chapters[ch.chapter_id] = ch_artifact
        _persist_checkpoint(
            checkpoint_path,
            project_dir=proj_dir,
            job_id=script_artifact.job_id,
            chapters_by_id=checkpoint_chapters,
        )

    total_dur = sum(c.duration_ms for c in chapter_results)
    artifact = VoiceManifestArtifact(
        job_id=script_artifact.job_id,
        script_source_sha256=script_artifact.source_sha256,
        provider=provider.name,
        prod_mode=prod,
        voice_consent=consent_record,
        chapters=chapter_results,
        total_duration_ms=total_dur,
        total_cost_usd=round(total_cost, 6),
        warnings=all_warnings,
    )
    atomic_write_json(manifest_path, artifact.model_dump(mode="json"))
    try:
        if (
            not checkpoint_path.is_symlink()
            and not checkpoint_path.parent.is_symlink()
            and checkpoint_path.is_file()
            and proj_dir.resolve() in checkpoint_path.resolve().parents
        ):
            checkpoint_path.unlink()
    except OSError:
        pass

    if telemetry is not None:
        elapsed_ms = int(round((time.monotonic() - t0) * 1000))
        telemetry.record_stage_timing("s4_voice", elapsed_ms)

    return artifact


def synthesize_voice_file(
    script_compiled_path: Path | str,
    *,
    provider_name: Literal["fish_audio", "edge_tts"] = "fish_audio",
    voice_id: str = "",
    prod: bool = False,
    pron_strategy: Literal["phoneme", "homophone"] = "phoneme",
    custom_voice: bool = False,
    ref_audio_path: Optional[Path | str] = None,
    ref_text: Optional[str] = None,
    confirm_voice_consent: bool = False,
    voice_speaker: Optional[str] = None,
    consent_proof_path: Optional[Path | str] = None,
    consent_proof_sha256: Optional[str] = None,
    max_cost_usd: Optional[float] = None,
    api_url: str = DEFAULT_FISH_API_URL,
    model: str = DEFAULT_FISH_MODEL,
    allow_local_http: bool = False,
    force: bool = False,
    strict_linear: bool = False,
    out_dir: Optional[Path | str] = None,
    provider_override: Optional[TtsProvider] = None,
    cost_guard: Optional[CostGuard] = None,
    telemetry: Optional[TelemetryRecorder] = None,
) -> VoiceManifestArtifact:
    """High-level entry point reading `02_script_compiled.json` and producing `04_voice_manifest.json`."""
    src = Path(script_compiled_path)
    if not src.is_file():
        raise VoiceStageError("SCRIPT_COMPILED_MISSING", f"Compiled script not found: {src}")
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
        script_artifact = ScriptCompiledArtifact.model_validate(raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise VoiceStageError(
            "SCRIPT_COMPILED_INVALID",
            f"Invalid 02_script_compiled.json: {exc}",
        ) from exc

    proj_dir = Path(out_dir) if out_dir is not None else src.parent
    active_cost_guard = cost_guard if cost_guard is not None else CostGuard(max_cost_usd=max_cost_usd)

    if provider_override is not None:
        provider = provider_override
    elif provider_name == "fish_audio":
        provider = FishAudioAdapter(
            api_url=api_url,
            model=model,
            pron_strategy=pron_strategy,
            cost_guard=active_cost_guard,
            allow_local_http=allow_local_http,
        )
    elif provider_name == "edge_tts":
        provider = EdgeTtsAdapter(cost_guard=active_cost_guard)
    else:
        raise VoiceStageError("TTS_PROVIDER_UNKNOWN", f"Unsupported TTS provider: {provider_name!r}")

    return synthesize_voice_stage(
        script_artifact,
        project_dir=proj_dir,
        provider=provider,
        voice_id=voice_id,
        prod=prod,
        pron_strategy=pron_strategy if provider.name == "fish_audio" else "none",
        custom_voice=custom_voice,
        ref_audio_path=Path(ref_audio_path) if ref_audio_path is not None else None,
        ref_text=ref_text,
        confirm_voice_consent=confirm_voice_consent,
        voice_speaker=voice_speaker,
        consent_proof_path=Path(consent_proof_path) if consent_proof_path is not None else None,
        consent_proof_sha256=consent_proof_sha256,
        force=force,
        strict_linear=strict_linear,
        telemetry=telemetry,
    )


def _cmd_voice(args: argparse.Namespace) -> int:
    try:
        artifact = synthesize_voice_file(
            args.script_compiled,
            provider_name=args.provider,
            voice_id=args.voice_id or "",
            prod=args.prod,
            pron_strategy=args.pron_strategy,
            custom_voice=args.custom_voice,
            ref_audio_path=args.ref_audio,
            ref_text=args.ref_text,
            confirm_voice_consent=args.confirm_voice_consent,
            voice_speaker=args.voice_speaker,
            consent_proof_path=args.consent_proof,
            consent_proof_sha256=args.consent_proof_sha256,
            max_cost_usd=args.max_cost_usd,
            api_url=args.api_url,
            model=args.model,
            allow_local_http=args.allow_local_http,
            force=args.force,
            strict_linear=args.strict_linear,
            out_dir=args.out_dir,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(artifact.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        print(
            f"Stage 4 Voice OK: job={artifact.job_id} provider={artifact.provider} "
            f"chapters={len(artifact.chapters)} total_dur={artifact.total_duration_ms}ms "
            f"cost=${artifact.total_cost_usd:.5f}"
        )
        for w in artifact.warnings:
            print(f"  WARN: {w}")
    return 0


def add_voice_subparser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "voice",
        help="Stage 4: Chapter TTS synthesis + voice consent audit + -18 LUFS/-3 dBTP pre-equalization",
    )
    p.add_argument("script_compiled", type=str, help="Path to 02_script_compiled.json")
    p.add_argument(
        "--provider",
        choices=["fish_audio", "edge_tts"],
        default="fish_audio",
        help="TTS provider (edge_tts is strictly dev-only)",
    )
    p.add_argument("--voice-id", type=str, default="", help="Voice / reference_id")
    p.add_argument(
        "--pron-strategy",
        choices=["phoneme", "homophone"],
        default="phoneme",
        help="Pronunciation override strategy for Fish Audio (default: phoneme)",
    )
    p.add_argument("--prod", action="store_true", help="Production mode (blocks edge_tts)")
    p.add_argument(
        "--custom-voice",
        action="store_true",
        help="Mark voice_id as custom/cloned voice (requires --confirm-voice-consent)",
    )
    p.add_argument("--ref-audio", type=str, default=None, help="Reference audio path for cloning")
    p.add_argument("--ref-text", type=str, default=None, help="Transcript of reference audio")
    p.add_argument(
        "--confirm-voice-consent",
        action="store_true",
        help="Confirm speaker consent and persist structured VoiceConsentRecord",
    )
    p.add_argument("--voice-speaker", type=str, default=None, help="Speaker name for consent record")
    p.add_argument("--consent-proof", type=str, default=None, help="Consent proof file path")
    p.add_argument(
        "--consent-proof-sha256",
        type=str,
        default=None,
        help="Explicit 64-hex SHA-256 of consent proof",
    )
    p.add_argument("--max-cost-usd", type=float, default=None, help="Hard TTS budget cap in USD")
    p.add_argument("--api-url", type=str, default=DEFAULT_FISH_API_URL, help="Fish Audio API URL")
    p.add_argument("--model", type=str, default=DEFAULT_FISH_MODEL, help="Fish Audio model")
    p.add_argument("--allow-local-http", action="store_true", help="Allow http://127.0.0.1 for local dev")
    p.add_argument("--force", action="store_true", help="Bypass audio_hash cache and re-synthesize")
    p.add_argument("--strict-linear", action="store_true", help="Fail if FFmpeg falls back to dynamic loudnorm")
    p.add_argument("--out-dir", type=str, default=None, help="Output project directory")
    p.add_argument("--json", action="store_true", help="Output manifest as JSON")
    p.set_defaults(func=_cmd_voice)
