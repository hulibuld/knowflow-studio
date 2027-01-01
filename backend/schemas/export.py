"""Stage 6b final export & 6-item QA report schemas (`qa_report.json`, `06_export_manifest.json`)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

QACheckStatus = Literal["PASS", "WARN", "FAIL"]


class QACheckResultSchema(BaseModel):
    """Single named QA check result (checks 1..6)."""

    model_config = ConfigDict(extra="forbid")

    check_id: int = Field(..., ge=1, le=6)
    name: str = Field(..., min_length=1)
    status: QACheckStatus
    severity_on_fail: Literal["FAIL", "WARN"] = "FAIL"
    summary: str = Field(..., min_length=1)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class LoudnormMeasurementSchema(BaseModel):
    """Two-pass EBU R128 loudnorm measurement & target metadata."""

    model_config = ConfigDict(extra="forbid")

    input_i: Optional[float] = Field(default=None, allow_inf_nan=False)
    input_tp: Optional[float] = Field(default=None, allow_inf_nan=False)
    input_lra: Optional[float] = Field(default=None, allow_inf_nan=False)
    input_thresh: Optional[float] = Field(default=None, allow_inf_nan=False)
    target_offset: Optional[float] = Field(default=None, allow_inf_nan=False)
    output_i: Optional[float] = Field(default=None, allow_inf_nan=False)
    output_tp: Optional[float] = Field(default=None, allow_inf_nan=False)
    normalization_type: Literal["linear", "dynamic", "silent_bypass"] = "linear"


class QAReportArtifact(BaseModel):
    """Root schema for `qa_report.json` (6 named QA checks)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    prod_mode: bool = False
    passed: bool
    video_path: str = Field(..., min_length=1)
    video_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    checks: List[QACheckResultSchema] = Field(..., min_length=6, max_length=6)
    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_six_named_ids_and_passed(self) -> "QAReportArtifact":
        ids = [c.check_id for c in self.checks]
        if ids != [1, 2, 3, 4, 5, 6]:
            raise ValueError(f"QAReportArtifact must contain check_ids [1..6] in order, got {ids}")
        expected_passed = all(c.status != "FAIL" for c in self.checks)
        if self.passed != expected_passed:
            raise ValueError(
                f"QAReportArtifact.passed ({self.passed}) != computed ({expected_passed})"
            )
        return self


class ExportManifestArtifact(BaseModel):
    """Root schema for `06_export_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    job_id: str = Field(..., min_length=1)
    prod_mode: bool = False
    hardsub_enabled: bool = True
    ai_label_enabled: bool = True
    fps: int = Field(..., ge=24, le=60)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    video_duration_ms: int = Field(..., gt=0)
    audio_duration_ms: int = Field(..., gt=0)
    final_mp4_path: str = Field(..., min_length=1)
    final_mp4_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    captions_ass_path: Optional[str] = None
    captions_srt_path: Optional[str] = None
    qa_report_path: str = Field(..., min_length=1)
    loudnorm: LoudnormMeasurementSchema
    qa_passed: bool
    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_prod_invariants(self) -> "ExportManifestArtifact":
        if self.prod_mode and not self.ai_label_enabled:
            raise ValueError("prod_mode=True requires ai_label_enabled=True in ExportManifestArtifact")
        return self
