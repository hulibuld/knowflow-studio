"""Common job state, asset manifest, voice consent, and style-profile schemas (Pydantic v2)."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import re
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MIN_VISUAL_CHANGE_S = 3.5
_SHA256_PATTERN = r"^[a-f0-9]{64}$"


class JobStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class StageName(str, Enum):
    S1_INGEST = "s1_ingest"
    S2_SCRIPT = "s2_script"
    S3_STORYBOARD = "s3_storyboard"
    S4_VOICE = "s4_voice"
    S5_ALIGN = "s5_align"
    S6_EXPORT = "s6_export"


class ArtifactStatus(str, Enum):
    CLEAN = "clean"
    DIRTY = "dirty"
    MISSING = "missing"
    FAILED = "failed"


class AssetLicenseType(str, Enum):
    CC0 = "cc0"
    OFL = "ofl"
    USER_OWNED = "user_owned"
    MIT = "mit"
    UNKNOWN = "unknown"


ALLOWED_PROD_LICENSES = frozenset(e.value for e in AssetLicenseType if e != AssetLicenseType.UNKNOWN)


class VoiceConsentRecord(BaseModel):
    """Structured voice cloning consent audit record (`--confirm-voice-consent`)."""

    model_config = ConfigDict(extra="forbid")

    voice_id: str = Field(..., min_length=1)
    speaker: str = Field(..., min_length=1)
    confirmed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    consent_version: str = Field(default="1.0", min_length=1)
    proof_ref_sha256: str = Field(..., pattern=_SHA256_PATTERN)


class AssetManifestEntry(BaseModel):
    """Single tracked media, font, or audio asset in `asset_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    kind: str = Field(..., pattern=r"^(font|bgm|sfx|image|video|ref_audio)$")
    path: str = Field(..., min_length=1)
    license: AssetLicenseType = AssetLicenseType.UNKNOWN
    sha256: Optional[str] = Field(default=None, pattern=_SHA256_PATTERN)
    source_note: Optional[str] = None

    @field_validator("asset_id")
    @classmethod
    def _validate_asset_id(cls, value: str) -> str:
        if any(ord(ch) < 32 for ch in value) or ".." in value or value.endswith("."):
            raise ValueError(f"Invalid asset_id {value!r}")
        return value

    @field_validator("path")
    @classmethod
    def _validate_safe_path(cls, value: str) -> str:
        if any(ord(ch) < 32 for ch in value):
            raise ValueError(f"Asset path must not contain control or null bytes: {value!r}")
        norm = value.replace("\\", "/")
        if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
            raise ValueError(f"Asset path must be relative, not absolute: {value!r}")
        parts = norm.split("/")
        if ".." in parts:
            raise ValueError(f"Asset path must not contain '..': {value!r}")
        return value


class AssetManifest(BaseModel):
    """Job-level `asset_manifest.json` enforcing license gating (`--prod` blocks unknown)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    voice_consent: Optional[VoiceConsentRecord] = None
    assets: List[AssetManifestEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_asset_ids(self) -> "AssetManifest":
        seen: set[str] = set()
        for a in self.assets:
            if a.asset_id in seen:
                raise ValueError(f"Duplicate asset_id in asset_manifest.json: {a.asset_id!r}")
            seen.add(a.asset_id)
        return self

    def unknown_license_assets(self) -> List[AssetManifestEntry]:
        return [a for a in self.assets if a.license == AssetLicenseType.UNKNOWN]

    def validate_for_export(self, *, prod: bool) -> List[str]:
        """Return warnings in preview mode; raise ValueError in `--prod` mode on unknown licenses."""
        unknown = self.unknown_license_assets()
        if not unknown:
            return []
        ids = ", ".join(a.asset_id for a in unknown)
        if prod:
            raise ValueError(
                f"PROD_LICENSE_BLOCKED: unknown license assets cannot be exported in --prod: {ids}"
            )
        return [f"PREVIEW_UNKNOWN_LICENSE_WARN: {ids}"]


class ChapterHashState(BaseModel):
    """Dual-hash chapter state decoupling TTS (`audio_hash`) from visual layout (`visual_hash`)."""

    model_config = ConfigDict(extra="forbid")

    chapter_id: str = Field(..., pattern=r"^ch\d{2,}$")
    audio_hash: Optional[str] = Field(default=None, pattern=_SHA256_PATTERN)
    visual_hash: Optional[str] = Field(default=None, pattern=_SHA256_PATTERN)
    chapter_audio_dur_ms: Optional[int] = Field(default=None, ge=0)
    stage_status: Dict[StageName, ArtifactStatus] = Field(default_factory=dict)


class StyleProfileConfig(BaseModel):
    """Optional `--style-profile` contract with floor clamping (`>= 3.5s`)."""

    model_config = ConfigDict(extra="forbid")

    profile_name: str = "default"
    target_chars_per_sec: float = Field(default=4.8, gt=1.0, le=10.0, allow_inf_nan=False)
    estimated_visual_change_s: float = Field(default=4.5, gt=0.0, allow_inf_nan=False)
    effective_visual_change_s: float = Field(
        default=4.5, ge=MIN_VISUAL_CHANGE_S, allow_inf_nan=False
    )
    rhythm_clamped_to_floor: bool = False
    hook_style: Optional[str] = None
    max_beat_chars: int = Field(default=120, ge=17, le=300)

    @field_validator("effective_visual_change_s", mode="before")
    @classmethod
    def _clamp_floor(cls, v: Any) -> float:
        if isinstance(v, bool):
            raise ValueError("effective_visual_change_s must be a number, not bool")
        val = float(v)
        if not math.isfinite(val):
            raise ValueError("effective_visual_change_s must be a finite number")
        return max(MIN_VISUAL_CHANGE_S, val)


def merge_style_config(
    *,
    default_cfg: Optional[StyleProfileConfig] = None,
    profile_overrides: Optional[Dict[str, Any]] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[StyleProfileConfig, List[str]]:
    """Merge config with strict precedence: CLI > `--style-profile` > default."""
    base = (default_cfg or StyleProfileConfig()).model_dump()
    warnings: List[str] = []

    for layer_name, layer in (("style_profile", profile_overrides or {}), ("cli", cli_overrides or {})):
        for k, v in layer.items():
            if v is None or k not in base:
                continue
            if k == "effective_visual_change_s":
                warnings.append(
                    f"DERIVED_FIELD_IGNORED ({layer_name}): effective_visual_change_s is derived from estimated_visual_change_s"
                )
                continue
            base[k] = v

    raw_val = base["estimated_visual_change_s"]
    if isinstance(raw_val, bool):
        raise ValueError(f"estimated_visual_change_s must be a number, not bool: {raw_val!r}")
    raw_change_s = float(raw_val)
    if not math.isfinite(raw_change_s) or raw_change_s <= 0.0:
        raise ValueError(f"estimated_visual_change_s must be finite and > 0, got {raw_change_s!r}")

    if raw_change_s < MIN_VISUAL_CHANGE_S:
        base["effective_visual_change_s"] = MIN_VISUAL_CHANGE_S
        base["rhythm_clamped_to_floor"] = True
        warnings.append(
            f"RHYTHM_CLAMPED_TO_FLOOR: estimated_visual_change_s={raw_change_s}s clamped to {MIN_VISUAL_CHANGE_S}s"
        )
    else:
        base["effective_visual_change_s"] = raw_change_s
        base["rhythm_clamped_to_floor"] = False

    return StyleProfileConfig.model_validate(base), warnings


class JobState(BaseModel):
    """Filesystem SSOT job manifest stored at `jobs/<job_id>/job.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    title: str = Field(..., min_length=1)
    status: JobStatus = JobStatus.CREATED
    fps: int = Field(default=30, ge=24, le=60)
    prod_mode: bool = False
    allow_fast_beat: bool = False
    allow_degraded: bool = False
    max_cost_usd: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    script_source_sha256: Optional[str] = Field(default=None, pattern=_SHA256_PATTERN)
    storyboard_source_sha256: Optional[str] = Field(default=None, pattern=_SHA256_PATTERN)
    voice_consent: Optional[VoiceConsentRecord] = None
    chapters: Dict[str, ChapterHashState] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("job_id")
    @classmethod
    def _validate_safe_job_id(cls, value: str) -> str:
        if ".." in value or value.endswith("."):
            raise ValueError(
                f"Invalid job_id {value!r}: must not contain '..' or end with '.'"
            )
        return value
