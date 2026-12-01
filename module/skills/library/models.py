"""Typed, serializable DTOs for the dual-form hybrid RSI Skill Library."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import re
from typing import Any


_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,127}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_id(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value.strip()):
        raise ValueError(
            f"{field_name} must be lower snake_case starting with a letter (<=128 chars)"
        )
    return value.strip()


def _non_empty(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


class SkillLifecycleState(str, Enum):
    DRAFT = "draft"
    PROPOSED = "proposed"
    VERIFIED = "verified"
    PROMOTED = "promoted"
    DEPRECATED = "deprecated"
    REFUTED = "refuted"


class SkillGrade(str, Enum):
    USEFUL = "useful"
    MISLEADING = "misleading"
    WRONG = "wrong"
    NOT_APPLICABLE = "not_applicable"


class MisfitKind(str, Enum):
    LOUD = "loud"
    SILENT = "silent"


class VerificationVerdict(str, Enum):
    VERIFIED = "verified"
    REFUTED = "refuted"
    VOID = "void"


@dataclass(frozen=True, slots=True)
class SkillProvenance:
    source_task_id: str
    dev_pass_rate: float | None = None
    unseen_pass_rate: float | None = None
    heldout_pass_rate: float | None = None
    verifier_report_id: str | None = None
    library_hash: str = ""
    created_utc: str = field(default_factory=_utc_now)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_task_id": self.source_task_id,
            "dev_pass_rate": self.dev_pass_rate,
            "unseen_pass_rate": self.unseen_pass_rate,
            "heldout_pass_rate": self.heldout_pass_rate,
            "verifier_report_id": self.verifier_report_id,
            "library_hash": self.library_hash,
            "created_utc": self.created_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkillProvenance:
        return cls(
            source_task_id=str(data["source_task_id"]),
            dev_pass_rate=data.get("dev_pass_rate"),
            unseen_pass_rate=data.get("unseen_pass_rate"),
            heldout_pass_rate=data.get("heldout_pass_rate"),
            verifier_report_id=data.get("verifier_report_id"),
            library_hash=str(data.get("library_hash", "")),
            created_utc=str(data.get("created_utc", _utc_now())),
        )


def _default_grade_counts() -> dict[str, int]:
    return {g.value: 0 for g in SkillGrade}


@dataclass(frozen=True, slots=True)
class ExecutableSkillEntry:
    """Sandboxed composite Python skill that dynamically joins Agent tool allowlists."""

    skill_id: str
    version: int
    description: str
    trigger: str
    code: str
    parameters_schema: Mapping[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    )
    precondition_code: str = ""
    depends_on_skills: tuple[str, ...] = ()
    state: SkillLifecycleState = SkillLifecycleState.PROPOSED
    evidence: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    grade_counts: Mapping[str, int] = field(default_factory=_default_grade_counts)
    provenance: SkillProvenance | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "skill_id", _validate_id(self.skill_id, field_name="skill_id")
        )
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("version must be an integer >= 1")
        object.__setattr__(
            self, "description", _non_empty(self.description, field_name="description")
        )
        object.__setattr__(
            self, "trigger", _non_empty(self.trigger, field_name="trigger")
        )
        object.__setattr__(self, "code", _non_empty(self.code, field_name="code"))
        object.__setattr__(
            self,
            "depends_on_skills",
            tuple(_validate_id(s, field_name="depends_on_skills item") for s in self.depends_on_skills),
        )
        if self.skill_id in self.depends_on_skills:
            raise ValueError(f"skill {self.skill_id!r} cannot depend on itself")
        state = (
            self.state
            if isinstance(self.state, SkillLifecycleState)
            else SkillLifecycleState(self.state)
        )
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "evidence", tuple(str(e) for e in self.evidence))
        object.__setattr__(self, "limits", tuple(str(l) for l in self.limits))
        counts = _default_grade_counts()
        for k, v in dict(self.grade_counts).items():
            if k in counts:
                counts[k] = int(v)
        object.__setattr__(self, "grade_counts", counts)

    def as_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "version": self.version,
            "description": self.description,
            "trigger": self.trigger,
            "precondition_code": self.precondition_code,
            "code": self.code,
            "parameters_schema": dict(self.parameters_schema),
            "depends_on_skills": list(self.depends_on_skills),
            "state": self.state.value,
            "evidence": list(self.evidence),
            "limits": list(self.limits),
            "grade_counts": dict(self.grade_counts),
            "provenance": None if self.provenance is None else self.provenance.as_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutableSkillEntry:
        prov_raw = data.get("provenance")
        return cls(
            skill_id=str(data["skill_id"]),
            version=int(data.get("version", 1)),
            description=str(data["description"]),
            trigger=str(data["trigger"]),
            precondition_code=str(data.get("precondition_code", "")),
            code=str(data["code"]),
            parameters_schema=dict(data.get("parameters_schema") or {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }),
            depends_on_skills=tuple(data.get("depends_on_skills") or ()),
            state=SkillLifecycleState(data.get("state", "proposed")),
            evidence=tuple(data.get("evidence") or ()),
            limits=tuple(data.get("limits") or ()),
            grade_counts=dict(data.get("grade_counts") or _default_grade_counts()),
            provenance=None if prov_raw is None else SkillProvenance.from_dict(prov_raw),
        )


@dataclass(frozen=True, slots=True)
class PlaybookEntry:
    """ASPIRE-style State-Now strategic guidance + runnable code snippet."""

    entry_id: str
    topic: str
    title: str
    trigger: str
    snippet: str
    why_it_works: str
    precondition_code: str = ""
    version: int = 1
    state: SkillLifecycleState = SkillLifecycleState.PROPOSED
    evidence: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    grade_counts: Mapping[str, int] = field(default_factory=_default_grade_counts)
    provenance: SkillProvenance | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "entry_id", _validate_id(self.entry_id, field_name="entry_id")
        )
        object.__setattr__(
            self, "topic", _validate_id(self.topic, field_name="topic")
        )
        object.__setattr__(self, "title", _non_empty(self.title, field_name="title"))
        object.__setattr__(
            self, "trigger", _non_empty(self.trigger, field_name="trigger")
        )
        object.__setattr__(
            self, "snippet", _non_empty(self.snippet, field_name="snippet")
        )
        object.__setattr__(
            self,
            "why_it_works",
            _non_empty(self.why_it_works, field_name="why_it_works"),
        )
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("version must be an integer >= 1")
        state = (
            self.state
            if isinstance(self.state, SkillLifecycleState)
            else SkillLifecycleState(self.state)
        )
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "evidence", tuple(str(e) for e in self.evidence))
        object.__setattr__(self, "limits", tuple(str(l) for l in self.limits))
        counts = _default_grade_counts()
        for k, v in dict(self.grade_counts).items():
            if k in counts:
                counts[k] = int(v)
        object.__setattr__(self, "grade_counts", counts)

    @property
    def prose_word_count(self) -> int:
        prose = " ".join(
            [self.title, self.trigger, self.why_it_works, *self.evidence, *self.limits]
        )
        return len(prose.split())

    def as_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "topic": self.topic,
            "title": self.title,
            "trigger": self.trigger,
            "precondition_code": self.precondition_code,
            "snippet": self.snippet,
            "why_it_works": self.why_it_works,
            "version": self.version,
            "state": self.state.value,
            "evidence": list(self.evidence),
            "limits": list(self.limits),
            "grade_counts": dict(self.grade_counts),
            "provenance": None if self.provenance is None else self.provenance.as_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlaybookEntry:
        prov_raw = data.get("provenance")
        return cls(
            entry_id=str(data["entry_id"]),
            topic=str(data["topic"]),
            title=str(data["title"]),
            trigger=str(data["trigger"]),
            precondition_code=str(data.get("precondition_code", "")),
            snippet=str(data["snippet"]),
            why_it_works=str(data["why_it_works"]),
            version=int(data.get("version", 1)),
            state=SkillLifecycleState(data.get("state", "proposed")),
            evidence=tuple(data.get("evidence") or ()),
            limits=tuple(data.get("limits") or ()),
            grade_counts=dict(data.get("grade_counts") or _default_grade_counts()),
            provenance=None if prov_raw is None else SkillProvenance.from_dict(prov_raw),
        )


@dataclass(frozen=True, slots=True)
class SkillGradeRecord:
    """Worker feedback grading a consulted skill as useful/misleading/wrong/n-a."""

    target_kind: str  # "executable" | "playbook"
    target_id: str
    grade: SkillGrade
    task_id: str
    note: str = ""
    misfit_kind: MisfitKind | None = None
    suggested_precondition: str = ""
    suggested_trigger: str = ""

    def __post_init__(self) -> None:
        if self.target_kind not in {"executable", "playbook"}:
            raise ValueError("target_kind must be 'executable' or 'playbook'")
        object.__setattr__(
            self, "target_id", _validate_id(self.target_id, field_name="target_id")
        )
        grade = self.grade if isinstance(self.grade, SkillGrade) else SkillGrade(self.grade)
        object.__setattr__(self, "grade", grade)
        if self.misfit_kind is not None and not isinstance(self.misfit_kind, MisfitKind):
            object.__setattr__(self, "misfit_kind", MisfitKind(self.misfit_kind))

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_kind": self.target_kind,
            "target_id": self.target_id,
            "grade": self.grade.value,
            "task_id": self.task_id,
            "note": self.note,
            "misfit_kind": None if self.misfit_kind is None else self.misfit_kind.value,
            "suggested_precondition": self.suggested_precondition,
            "suggested_trigger": self.suggested_trigger,
        }


@dataclass(frozen=True, slots=True)
class SkillEditProposal:
    """Proposed patch to an existing promoted ExecutableSkill or PlaybookEntry."""

    target_kind: str  # "executable" | "playbook"
    target_id: str
    reason: str
    updated_trigger: str | None = None
    updated_precondition_code: str | None = None
    updated_code_or_snippet: str | None = None
    updated_limits: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.target_kind not in {"executable", "playbook"}:
            raise ValueError("target_kind must be 'executable' or 'playbook'")
        object.__setattr__(
            self, "target_id", _validate_id(self.target_id, field_name="target_id")
        )
        object.__setattr__(self, "reason", _non_empty(self.reason, field_name="reason"))
        object.__setattr__(self, "updated_limits", tuple(str(x) for x in self.updated_limits))

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_kind": self.target_kind,
            "target_id": self.target_id,
            "reason": self.reason,
            "updated_trigger": self.updated_trigger,
            "updated_precondition_code": self.updated_precondition_code,
            "updated_code_or_snippet": self.updated_code_or_snippet,
            "updated_limits": list(self.updated_limits),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkillEditProposal:
        return cls(
            target_kind=str(data["target_kind"]),
            target_id=str(data["target_id"]),
            reason=str(data["reason"]),
            updated_trigger=data.get("updated_trigger"),
            updated_precondition_code=data.get("updated_precondition_code"),
            updated_code_or_snippet=data.get("updated_code_or_snippet"),
            updated_limits=tuple(data.get("updated_limits") or ()),
        )


@dataclass(frozen=True, slots=True)
class SkillReport:
    """Output of a Stage-1 Proposer worker: library grades + proposed skills/edits."""

    task_id: str
    library_hash: str
    grades: tuple[SkillGradeRecord, ...] = ()
    proposed_executable_skills: tuple[ExecutableSkillEntry, ...] = ()
    proposed_playbook_entries: tuple[PlaybookEntry, ...] = ()
    proposed_edits: tuple[SkillEditProposal, ...] = ()

    @property
    def has_proposals(self) -> bool:
        return bool(
            self.proposed_executable_skills
            or self.proposed_playbook_entries
            or self.proposed_edits
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "library_hash": self.library_hash,
            "grades": [g.as_dict() for g in self.grades],
            "proposed_executable_skills": [
                s.as_dict() for s in self.proposed_executable_skills
            ],
            "proposed_playbook_entries": [
                p.as_dict() for p in self.proposed_playbook_entries
            ],
            "proposed_edits": [e.as_dict() for e in self.proposed_edits],
        }


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Output of the Blind Verifier testing whether proposed skills transmit."""

    report_id: str
    task_id: str
    proposal_digest: str
    verdict: VerificationVerdict
    attempts_used: int
    passed_seeds: int
    total_seeds: int
    reading_rules_ok: bool
    gaps: tuple[str, ...] = ()
    verifier_workspace: str = ""
    verified_utc: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        verdict = (
            self.verdict
            if isinstance(self.verdict, VerificationVerdict)
            else VerificationVerdict(self.verdict)
        )
        object.__setattr__(self, "verdict", verdict)
        if not self.reading_rules_ok and verdict is VerificationVerdict.VERIFIED:
            raise ValueError("verification cannot be VERIFIED when reading_rules_ok is False")

    @property
    def pass_rate(self) -> float:
        return 0.0 if self.total_seeds <= 0 else self.passed_seeds / self.total_seeds

    def as_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "task_id": self.task_id,
            "proposal_digest": self.proposal_digest,
            "verdict": self.verdict.value,
            "attempts_used": self.attempts_used,
            "passed_seeds": self.passed_seeds,
            "total_seeds": self.total_seeds,
            "pass_rate": self.pass_rate,
            "reading_rules_ok": self.reading_rules_ok,
            "gaps": list(self.gaps),
            "verifier_workspace": self.verifier_workspace,
            "verified_utc": self.verified_utc,
        }


__all__ = [
    "ExecutableSkillEntry",
    "MisfitKind",
    "PlaybookEntry",
    "SkillEditProposal",
    "SkillGrade",
    "SkillGradeRecord",
    "SkillLifecycleState",
    "SkillProvenance",
    "SkillReport",
    "VerificationReport",
    "VerificationVerdict",
]
