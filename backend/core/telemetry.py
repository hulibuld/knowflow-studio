"""Cost circuit breaker (`--max-cost-usd`) and scrubbed `telemetry.json` recorder."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from .security import Scrubber, build_default_scrubber
from .storage import atomic_write_json

CostCategory = Literal["llm", "llm_auto_repair", "tts", "asr", "vlm"]


class CostBudgetExceededError(RuntimeError):
    """Raised when a pre-call estimate or cumulative spend exceeds `--max-cost-usd`."""

    def __init__(
        self,
        *,
        category: str,
        operation: str,
        spent_usd: float,
        requested_usd: float,
        max_cost_usd: float,
        phase: Literal["pre_call_estimate", "post_call_cumulative"],
    ) -> None:
        self.category = category
        self.operation = operation
        self.spent_usd = spent_usd
        self.requested_usd = requested_usd
        self.max_cost_usd = max_cost_usd
        self.phase = phase
        super().__init__(
            f"COST_BUDGET_EXCEEDED ({phase}): {category}/{operation} "
            f"projected ${spent_usd + requested_usd:.6f} > max_cost_usd ${max_cost_usd:.6f}"
        )


@dataclass
class CostEntry:
    timestamp: str
    category: CostCategory
    operation: str
    provider: str
    model: str
    estimated_usd: float
    actual_usd: float
    input_units: int = 0
    output_units: int = 0
    unit_type: str = "tokens"


def _require_finite_non_negative(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number, not bool: {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


class CostGuard:
    """Enforces pre-call estimate interception AND cumulative hard cap (`--max-cost-usd`)."""

    def __init__(self, max_cost_usd: Optional[float] = None) -> None:
        self.max_cost_usd = (
            _require_finite_non_negative("max_cost_usd", max_cost_usd)
            if max_cost_usd is not None
            else None
        )
        self.spent_usd: float = 0.0
        self.entries: List[CostEntry] = []

    def _exceeds_cap(self, projected: float) -> bool:
        if self.max_cost_usd is None:
            return False
        if self.max_cost_usd == 0.0:
            return projected > 0.0
        return projected > self.max_cost_usd + 1e-9

    def check_pre_call(
        self,
        *,
        category: CostCategory,
        operation: str,
        estimated_usd: float,
    ) -> None:
        """Intercept BEFORE making a paid API call if estimated cost would breach budget."""
        est = _require_finite_non_negative("estimated_usd", estimated_usd)
        if self._exceeds_cap(self.spent_usd + est):
            raise CostBudgetExceededError(
                category=category,
                operation=operation,
                spent_usd=self.spent_usd,
                requested_usd=est,
                max_cost_usd=self.max_cost_usd,  # type: ignore[arg-type]
                phase="pre_call_estimate",
            )

    def record_actual(
        self,
        *,
        category: CostCategory,
        operation: str,
        provider: str,
        model: str,
        actual_usd: float,
        estimated_usd: float = 0.0,
        input_units: int = 0,
        output_units: int = 0,
        unit_type: str = "tokens",
    ) -> CostEntry:
        """Record actual cost after call and trip hard circuit breaker if cumulative cap exceeded."""
        act = _require_finite_non_negative("actual_usd", actual_usd)
        est = _require_finite_non_negative("estimated_usd", estimated_usd)
        entry = CostEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            category=category,
            operation=operation,
            provider=provider,
            model=model,
            estimated_usd=round(est, 9),
            actual_usd=round(act, 9),
            input_units=input_units,
            output_units=output_units,
            unit_type=unit_type,
        )
        self.entries.append(entry)
        prev_spent = self.spent_usd
        self.spent_usd += act
        if self._exceeds_cap(self.spent_usd):
            raise CostBudgetExceededError(
                category=category,
                operation=operation,
                spent_usd=prev_spent,
                requested_usd=act,
                max_cost_usd=self.max_cost_usd,  # type: ignore[arg-type]
                phase="post_call_cumulative",
            )
        return entry

    def summary(self) -> Dict[str, Any]:
        by_cat: Dict[str, float] = {}
        for e in self.entries:
            by_cat[e.category] = round(by_cat.get(e.category, 0.0) + e.actual_usd, 6)
        return {
            "max_cost_usd": self.max_cost_usd,
            "spent_usd": round(self.spent_usd, 6),
            "remaining_usd": (
                round(max(0.0, self.max_cost_usd - self.spent_usd), 6)
                if self.max_cost_usd is not None
                else None
            ),
            "call_count": len(self.entries),
            "by_category_usd": by_cat,
        }


@dataclass
class TelemetryRecorder:
    """Job-level scrubbed telemetry writer (`jobs/<job_id>/telemetry.json`)."""

    job_id: str
    scrubber: Scrubber = field(default_factory=build_default_scrubber)
    cost_guard: CostGuard = field(default_factory=CostGuard)
    stage_timings_ms: Dict[str, int] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def record_stage_timing(self, stage: str, elapsed_ms: int) -> None:
        val = _require_finite_non_negative("elapsed_ms", elapsed_ms)
        self.stage_timings_ms[stage] = max(0, int(round(val)))

    def record_event(self, event_type: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "details": self.scrubber.scrub_obj(details or {}),
            }
        )

    def record_warning(self, message: str) -> None:
        self.warnings.append(self.scrubber.scrub_text(message))

    def record_exception(self, stage: str, exc: BaseException) -> None:
        self.events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event_type": "exception",
                "details": {
                    "stage": stage,
                    "error_type": type(exc).__name__,
                    "traceback": self.scrubber.scrub_exception(exc),
                },
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        raw = {
            "schema_version": "1.0",
            "job_id": self.job_id,
            "created_at": self.created_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "stage_timings_ms": self.stage_timings_ms,
            "cost": self.cost_guard.summary(),
            "cost_entries": [e.__dict__ for e in self.cost_guard.entries],
            "warnings": self.warnings,
            "events": self.events,
        }
        return self.scrubber.scrub_obj(raw)

    def save(self, target_path: Path | str) -> Path:
        return atomic_write_json(target_path, self.to_dict())
