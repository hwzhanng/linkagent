"""Backend-neutral DTOs for large-scale Greenhouse + Sorting Workbench RSI tasks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, slots=True)
class GreenhouseTaskSpec:
    """Declarative specification of one greenhouse harvest/sorting benchmark task."""

    task_id: str
    family: str
    description: str
    goal_type: str
    target_zones: tuple[str, ...]
    target_count: int = 1
    required_grades: tuple[str, ...] = ("grade_a",)
    max_steps: int = 200
    required_capabilities: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError("family must be a non-empty string")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("description must be a non-empty string")
        if not self.target_zones:
            raise ValueError("target_zones must not be empty")
        if self.target_count < 1:
            raise ValueError("target_count must be >= 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "description": self.description,
            "goal_type": self.goal_type,
            "target_zones": list(self.target_zones),
            "target_count": self.target_count,
            "required_grades": list(self.required_grades),
            "max_steps": self.max_steps,
            "required_capabilities": list(self.required_capabilities),
            "prerequisites": list(self.prerequisites),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GreenhouseTaskSpec:
        return cls(
            task_id=str(data["task_id"]),
            family=str(data["family"]),
            description=str(data["description"]),
            goal_type=str(data["goal_type"]),
            target_zones=tuple(data["target_zones"]),
            target_count=int(data.get("target_count", 1)),
            required_grades=tuple(data.get("required_grades") or ("grade_a",)),
            max_steps=int(data.get("max_steps", 200)),
            required_capabilities=tuple(data.get("required_capabilities") or ()),
            prerequisites=tuple(data.get("prerequisites") or ()),
        )


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    """Host-recorded outcome separating operational program_ok from oracle task_success."""

    task_id: str
    seed: int
    program_ok: bool
    task_success: bool
    termination_reason: str
    steps_used: int
    max_steps: int
    wall_time_s: float
    non_privileged_audit_ok: bool = True
    failure_code: str | None = None
    detail_code: str | None = None
    failing_primitive: str | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(dict(self.metrics)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "program_ok": self.program_ok,
            "task_success": self.task_success,
            "termination_reason": self.termination_reason,
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "wall_time_s": self.wall_time_s,
            "non_privileged_audit_ok": self.non_privileged_audit_ok,
            "failure_code": self.failure_code,
            "detail_code": self.detail_code,
            "failing_primitive": self.failing_primitive,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeOutcome:
        return cls(
            task_id=str(data["task_id"]),
            seed=int(data["seed"]),
            program_ok=bool(data["program_ok"]),
            task_success=bool(data["task_success"]),
            termination_reason=str(data["termination_reason"]),
            steps_used=int(data["steps_used"]),
            max_steps=int(data["max_steps"]),
            wall_time_s=float(data["wall_time_s"]),
            non_privileged_audit_ok=bool(data.get("non_privileged_audit_ok", True)),
            failure_code=data.get("failure_code"),
            detail_code=data.get("detail_code"),
            failing_primitive=data.get("failing_primitive"),
            metrics=dict(data.get("metrics") or {}),
        )


__all__ = ["EpisodeOutcome", "GreenhouseTaskSpec"]
