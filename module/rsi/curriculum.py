"""Dynamic Curriculum Scheduler and end-to-end 3-Phase RSI Campaign Orchestrator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from module.sim import GreenhouseBackend, PUBLIC_PRIMITIVE_NAMES
from module.skills.core import Clock, SystemClock
from module.skills.library import SkillLibraryStore, VerificationVerdict
from proto.greenhouse import GreenhouseTaskSpec
from .evaluator import BatchEvalResult, SplitEvaluator
from .evosearch import (
    DeterministicEvoCandidateGenerator,
    EvoCandidateGenerator,
    EvoSearchEngine,
    EvoSearchResult,
)
from .loop import (
    BlindVerifierRunner,
    CurationSummary,
    ProposerRunner,
    SkillCurator,
    Stage1Result,
)
from .provenance import (
    SeedingAuditReport,
    audit_seed_partitions,
    seal_validation_environment,
)
from .strategy import (
    DeterministicBlindVerifier,
    DeterministicDiagnosticProposer,
    ProposerStrategy,
    VerifierStrategy,
)


@dataclass(frozen=True, slots=True)
class CampaignConfig:
    """Pinned seed splits and thresholds for one reproducible RSI campaign."""

    dev_seeds: tuple[int, ...] = (51, 52, 53, 54, 55, 56)
    unseen_seeds: tuple[int, ...] = (66, 67, 68, 69)
    heldout_seeds: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    verify_seed_count: int = 4
    max_debug_rounds: int = 4
    dev_target_rate: float = 0.90
    heldout_target_threshold: float = 0.85
    verify_pass_threshold: float = 0.75
    overfit_max_gap: float = 0.25
    enable_rerun_sweep: bool = True
    enable_evosearch: bool = True
    evosearch_k: int = 4
    evosearch_max_iters: int = 3
    require_clean_git_for_seal: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "dev_seeds": list(self.dev_seeds),
            "unseen_seeds": list(self.unseen_seeds),
            "heldout_seeds": list(self.heldout_seeds),
            "verify_seed_count": self.verify_seed_count,
            "max_debug_rounds": self.max_debug_rounds,
            "dev_target_rate": self.dev_target_rate,
            "heldout_target_threshold": self.heldout_target_threshold,
            "verify_pass_threshold": self.verify_pass_threshold,
            "overfit_max_gap": self.overfit_max_gap,
            "enable_rerun_sweep": self.enable_rerun_sweep,
            "enable_evosearch": self.enable_evosearch,
            "evosearch_k": self.evosearch_k,
            "evosearch_max_iters": self.evosearch_max_iters,
            "require_clean_git_for_seal": self.require_clean_git_for_seal,
        }


@dataclass(frozen=True, slots=True)
class CurriculumDecision:
    round_index: int
    picked_task_id: str
    reason: str
    deferred: tuple[tuple[str, str], ...]
    covered_capabilities: tuple[str, ...]
    library_hash: str
    anti_starvation_triggered: bool = False

    def as_markdown(self) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        lines = [
            f"## Round {self.round_index} — {stamp} (library_hash={self.library_hash})",
            f"- **Library covers**: {', '.join(self.covered_capabilities) or '(empty)'}",
            f"- **Picked**: `{self.picked_task_id}`"
            + (" *(anti-starvation override)*" if self.anti_starvation_triggered else ""),
            f"- **Why**: {self.reason}",
        ]
        if self.deferred:
            lines.append("- **Deferred**:")
            for tid, why in self.deferred:
                lines.append(f"  - `{tid}` until {why}")
        lines.append("")
        return "\n".join(lines)


class CurriculumScheduler:
    """ASPIRE-style dynamic curriculum: feed thin capabilities, defer unmet prereqs, prevent starvation."""

    def __init__(self, *, anti_starvation_rounds: int = 2) -> None:
        self._anti_starvation_rounds = max(1, int(anti_starvation_rounds))
        self._defer_counts: dict[str, int] = {}
        self._covered_capabilities: set[str] = set()

    def mark_capabilities_covered(self, capabilities: Sequence[str]) -> None:
        self._covered_capabilities.update(capabilities)

    def select_next(
        self,
        *,
        round_index: int,
        pending_tasks: Sequence[GreenhouseTaskSpec],
        library_store: SkillLibraryStore,
    ) -> CurriculumDecision:
        if not pending_tasks:
            raise ValueError("pending_tasks must not be empty")

        promoted_ids = {s.skill_id for s in library_store.list_promoted_executables()}
        covered = set(self._covered_capabilities) | promoted_ids

        ready: list[tuple[int, GreenhouseTaskSpec, str]] = []
        deferred: list[tuple[GreenhouseTaskSpec, list[str]]] = []

        for task in pending_tasks:
            missing_prereqs = [p for p in task.prerequisites if p not in covered]
            if not missing_prereqs:
                # Prioritize tasks that feed thin/uncovered capabilities & shorter step budgets first
                teaches_new = any(c not in covered for c in task.required_capabilities)
                score = (0 if teaches_new else 1) * 100 + len(task.prerequisites) * 10 + task.target_count
                reason = (
                    f"prerequisites met ({list(task.prerequisites) or 'none'}); "
                    f"teaches {list(task.required_capabilities)}"
                )
                ready.append((score, task, reason))
            else:
                deferred.append((task, missing_prereqs))

        if ready:
            ready.sort(key=lambda item: (item[0], item[1].task_id))
            _, chosen, reason = ready[0]
            for dtask, _ in deferred:
                self._defer_counts[dtask.task_id] = self._defer_counts.get(dtask.task_id, 0) + 1
            self._defer_counts.pop(chosen.task_id, None)
            return CurriculumDecision(
                round_index=round_index,
                picked_task_id=chosen.task_id,
                reason=reason,
                deferred=tuple(
                    (t.task_id, f"missing capabilities {missing}")
                    for t, missing in deferred
                ),
                covered_capabilities=tuple(sorted(covered)),
                library_hash=library_store.library_hash,
                anti_starvation_triggered=False,
            )

        # Anti-starvation: pick task deferred longest (or fewest missing prereqs) to learn from failure
        deferred.sort(
            key=lambda pair: (
                -self._defer_counts.get(pair[0].task_id, 0),
                len(pair[1]),
                pair[0].task_id,
            )
        )
        chosen, missing = deferred[0]
        starved = self._defer_counts.get(chosen.task_id, 0) >= self._anti_starvation_rounds
        self._defer_counts.pop(chosen.task_id, None)
        return CurriculumDecision(
            round_index=round_index,
            picked_task_id=chosen.task_id,
            reason=(
                f"anti-starvation dispatch despite missing prerequisites {missing}; "
                "let real failures guide skill discovery"
            ),
            deferred=tuple(
                (t.task_id, f"missing capabilities {m}") for t, m in deferred[1:]
            ),
            covered_capabilities=tuple(sorted(covered)),
            library_hash=library_store.library_hash,
            anti_starvation_triggered=starved or True,
        )


@dataclass
class TaskCampaignRecord:
    task_id: str
    status: str = "pending"  # pending | stage1_done | done
    skill_status: str = "none"  # none | proposed | verified | refuted | void | promoted
    library_hash_at_run: str = ""
    dev_pass_rate: float = 0.0
    unseen_pass_rate: float = 0.0
    heldout_pass_rate: float = 0.0
    overfit_warning: bool = False
    rerun_heldout_pass_rate: float | None = None
    rerun_library_hash: str | None = None
    harmful_library_regression: bool = False
    evosearch_heldout_pass_rate: float | None = None
    promoted_skills: list[str] = field(default_factory=list)

    @property
    def best_heldout_rate(self) -> float:
        rates = [self.heldout_pass_rate]
        if self.rerun_heldout_pass_rate is not None:
            rates.append(self.rerun_heldout_pass_rate)
        if self.evosearch_heldout_pass_rate is not None:
            rates.append(self.evosearch_heldout_pass_rate)
        return max(rates)

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "skill_status": self.skill_status,
            "library_hash_at_run": self.library_hash_at_run,
            "dev_pass_rate": round(self.dev_pass_rate, 4),
            "unseen_pass_rate": round(self.unseen_pass_rate, 4),
            "heldout_pass_rate": round(self.heldout_pass_rate, 4),
            "overfit_warning": self.overfit_warning,
            "rerun_heldout_pass_rate": (
                None
                if self.rerun_heldout_pass_rate is None
                else round(self.rerun_heldout_pass_rate, 4)
            ),
            "rerun_library_hash": self.rerun_library_hash,
            "harmful_library_regression": self.harmful_library_regression,
            "evosearch_heldout_pass_rate": (
                None
                if self.evosearch_heldout_pass_rate is None
                else round(self.evosearch_heldout_pass_rate, 4)
            ),
            "best_heldout_rate": round(self.best_heldout_rate, 4),
            "promoted_skills": list(self.promoted_skills),
        }


@dataclass(frozen=True, slots=True)
class CampaignReport:
    run_root: Path
    seeding_audit: SeedingAuditReport
    environment_sha256: str
    initial_library_hash: str
    final_library_hash: str
    task_records: tuple[TaskCampaignRecord, ...]
    promoted_executable_skills: tuple[str, ...]
    promoted_playbook_entries: tuple[str, ...]
    rerun_task_ids: tuple[str, ...]
    evosearch_task_ids: tuple[str, ...]
    curation_log: tuple[CurationSummary, ...]

    @property
    def mean_best_heldout_rate(self) -> float:
        if not self.task_records:
            return 0.0
        return sum(r.best_heldout_rate for r in self.task_records) / len(self.task_records)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_root": str(self.run_root),
            "seeding_audit": self.seeding_audit.as_dict(),
            "environment_sha256": self.environment_sha256,
            "initial_library_hash": self.initial_library_hash,
            "final_library_hash": self.final_library_hash,
            "mean_best_heldout_rate": round(self.mean_best_heldout_rate, 4),
            "promoted_executable_skills": list(self.promoted_executable_skills),
            "promoted_playbook_entries": list(self.promoted_playbook_entries),
            "rerun_task_ids": list(self.rerun_task_ids),
            "evosearch_task_ids": list(self.evosearch_task_ids),
            "tasks": [r.as_dict() for r in self.task_records],
            "curation_log": [c.as_dict() for c in self.curation_log],
        }


class CampaignOrchestrator:
    """Runs the complete 3-Phase ASPIRE RSI loop over a greenhouse task suite."""

    def __init__(
        self,
        *,
        run_root: str | Path,
        library_store: SkillLibraryStore,
        backend_factory: Callable[[], GreenhouseBackend],
        config: CampaignConfig | None = None,
        proposer_strategy: ProposerStrategy | None = None,
        verifier_strategy: VerifierStrategy | None = None,
        evo_generator: EvoCandidateGenerator | None = None,
        repo_root: str | Path | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._run_root = Path(run_root).expanduser().resolve()
        self._run_root.mkdir(parents=True, exist_ok=True)
        self._library = library_store
        self._backend_factory = backend_factory
        self._config = config or CampaignConfig()
        self._repo_root = repo_root
        self._clock = SystemClock() if clock is None else clock

        self._evaluator = SplitEvaluator(
            backend_factory=backend_factory,
            clock=self._clock,
        )
        self._proposer = ProposerRunner(
            evaluator=self._evaluator,
            strategy=proposer_strategy or DeterministicDiagnosticProposer(),
            max_debug_rounds=self._config.max_debug_rounds,
            dev_target_rate=self._config.dev_target_rate,
            overfit_max_gap=self._config.overfit_max_gap,
        )
        self._verifier = BlindVerifierRunner(
            evaluator=self._evaluator,
            strategy=verifier_strategy or DeterministicBlindVerifier(),
            max_attempts=2,
            verify_pass_threshold=self._config.verify_pass_threshold,
        )
        self._curator = SkillCurator(self._library)
        self._evo = EvoSearchEngine(
            evaluator=self._evaluator,
            generator=evo_generator or DeterministicEvoCandidateGenerator(),
            k_candidates=self._config.evosearch_k,
            max_iterations=self._config.evosearch_max_iters,
            target_rate=self._config.heldout_target_threshold,
        )
        self._scheduler = CurriculumScheduler()

    def run_campaign(
        self,
        tasks: Sequence[GreenhouseTaskSpec],
        *,
        resume: bool = False,
    ) -> CampaignReport:
        if not tasks:
            raise ValueError("campaign requires at least one task")
        initial_hash = self._library.library_hash

        # 0a. Audit seed partitions before spending any budget
        seeding_audit = audit_seed_partitions(
            dev_seeds=self._config.dev_seeds,
            unseen_seeds=self._config.unseen_seeds,
            heldout_seeds=self._config.heldout_seeds,
            backend_factory=self._backend_factory,
            task_spec=tasks[0],
        )
        if not seeding_audit.passed:
            raise ValueError(
                f"seeding audit failed: {'; '.join(seeding_audit.issues)}"
            )

        # 0b. Seal environment & persist campaign.json
        _, env_sha = seal_validation_environment(
            self._run_root,
            repo_root=self._repo_root,
            library_hash=initial_hash,
            require_clean_git=self._config.require_clean_git_for_seal,
        )
        (self._run_root / "campaign.json").write_text(
            json.dumps(
                {
                    "config": self._config.as_dict(),
                    "seeding_audit": seeding_audit.as_dict(),
                    "environment_sha256": env_sha,
                    "tasks": [t.as_dict() for t in tasks],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        tasks_by_id = {t.task_id: t for t in tasks}
        records = {t.task_id: TaskCampaignRecord(task_id=t.task_id) for t in tasks}
        state_path = self._run_root / "campaign_state.json"
        if resume and state_path.is_file():
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            for tid, raw in (saved.get("tasks") or {}).items():
                if tid in records:
                    records[tid] = _record_from_dict(raw)
            for cap in saved.get("covered_capabilities") or ():
                self._scheduler.mark_capabilities_covered((str(cap),))
            initial_hash = str(saved.get("initial_library_hash", initial_hash))

        pending = [t for t in tasks if records[t.task_id].status != "done"]
        curation_log: list[CurationSummary] = []
        curriculum_md = self._run_root / "curriculum.md"
        if not (resume and curriculum_md.is_file()):
            curriculum_md.write_text("# RSI Curriculum Log\n\n", encoding="utf-8")

        # Phases 1 & 2: Dynamic Curriculum -> Stage 1 -> Grade Repair -> Stage 2 Held-out -> Blind Verify -> Promote
        round_idx = 0
        while pending:
            round_idx += 1
            decision = self._scheduler.select_next(
                round_index=round_idx,
                pending_tasks=pending,
                library_store=self._library,
            )
            with curriculum_md.open("a", encoding="utf-8") as handle:
                handle.write(decision.as_markdown())

            task = tasks_by_id[decision.picked_task_id]
            pending = [t for t in pending if t.task_id != task.task_id]
            rec = records[task.task_id]
            rec.library_hash_at_run = self._library.library_hash

            task_dir = self._run_root / "tasks" / task.task_id
            stage1: Stage1Result = self._proposer.run_task(
                task_spec=task,
                task_dir=task_dir,
                library_store=self._library,
                dev_seeds=self._config.dev_seeds,
                unseen_seeds=self._config.unseen_seeds,
            )
            rec.status = "stage1_done"
            rec.dev_pass_rate = stage1.dev_result.pass_rate
            rec.unseen_pass_rate = stage1.unseen_result.pass_rate
            rec.overfit_warning = stage1.overfit_warning

            # Step 6a FIRST: immediately repair WRONG/MISLEADING grades before dispatching further work!
            grades_applied = self._curator.apply_grades_first(stage1.skill_report)

            # Stage 2: Freeze read-only library snapshot + Coordinator-owned held-out evaluation
            if stage1.dev_result.non_privileged_audit_ok:
                self._library.freeze_snapshot(task_dir / "validation" / "frozen_library")
                heldout_eval: BatchEvalResult = self._evaluator.evaluate_program(
                    task_spec=task,
                    program_source=stage1.best_code,
                    seeds=self._config.heldout_seeds,
                    partition="heldout",
                    output_root=task_dir / "validation",
                    library_store=self._library,
                    record_keyframes=False,
                )
                rec.heldout_pass_rate = heldout_eval.pass_rate
            else:
                rec.heldout_pass_rate = 0.0
            rec.status = "done"

            # Independent Blind Verification & Promotion track
            verification = None
            if stage1.skill_report.has_proposals:
                rec.skill_status = "proposed"
                verify_seeds = self._config.dev_seeds[: self._config.verify_seed_count]
                verify_dir = self._run_root / "verification" / task.task_id
                verification = self._verifier.verify_proposals(
                    task_spec=task,
                    skill_report=stage1.skill_report,
                    library_store=self._library,
                    verify_dir=verify_dir,
                    verify_seeds=verify_seeds,
                )
                rec.skill_status = verification.verdict.value

            curation = self._curator.curate_after_verification(
                report=stage1.skill_report,
                verification=verification,
                overfit_warning=stage1.overfit_warning,
                grades_already_applied=grades_applied,
            )
            curation_log.append(curation)
            if (
                curation.promoted_executable_ids
                or curation.promoted_playbook_ids
                or curation.applied_edit_ids
            ):
                rec.skill_status = "promoted"
                rec.promoted_skills.extend(curation.promoted_executable_ids)
                rec.promoted_skills.extend(curation.promoted_playbook_ids)
                rec.promoted_skills.extend(curation.applied_edit_ids)

            if rec.heldout_pass_rate >= self._config.heldout_target_threshold or (
                verification is not None
                and verification.verdict is VerificationVerdict.VERIFIED
            ):
                self._scheduler.mark_capabilities_covered(task.required_capabilities)

            self._save_state_atomic(records, initial_hash=initial_hash)
            self._write_progress(records)

        # Phase 3a: Rerun Sweep (non-destructive rerun against enriched library hash!)
        rerun_task_ids: list[str] = []
        if self._config.enable_rerun_sweep:
            final_phase2_hash = self._library.library_hash
            for task in tasks:
                rec = records[task.task_id]
                if (
                    rec.heldout_pass_rate < self._config.heldout_target_threshold
                    and rec.library_hash_at_run != final_phase2_hash
                    and rec.rerun_library_hash != final_phase2_hash
                ):
                    rerun_dir = self._run_root / "tasks" / task.task_id / "rerun_02"
                    rerun_s1 = self._proposer.run_task(
                        task_spec=task,
                        task_dir=rerun_dir,
                        library_store=self._library,
                        dev_seeds=self._config.dev_seeds,
                        unseen_seeds=self._config.unseen_seeds,
                    )
                    self._library.freeze_snapshot(rerun_dir / "validation" / "frozen_library")
                    rerun_heldout = self._evaluator.evaluate_program(
                        task_spec=task,
                        program_source=rerun_s1.best_code,
                        seeds=self._config.heldout_seeds,
                        partition="heldout",
                        output_root=rerun_dir / "validation",
                        library_store=self._library,
                        record_keyframes=False,
                    )
                    rec.rerun_heldout_pass_rate = rerun_heldout.pass_rate
                    rec.rerun_library_hash = final_phase2_hash
                    if rerun_heldout.pass_rate < rec.heldout_pass_rate:
                        rec.harmful_library_regression = True
                    rerun_task_ids.append(task.task_id)
            self._save_state_atomic(records, initial_hash=initial_hash)
            self._write_progress(records)

        # Phase 3b: EvoSearch escalation on tasks still below threshold
        evosearch_task_ids: list[str] = []
        if self._config.enable_evosearch:
            for task in tasks:
                rec = records[task.task_id]
                if (
                    rec.best_heldout_rate < self._config.heldout_target_threshold
                    and rec.evosearch_heldout_pass_rate is None
                ):
                    task_dir = self._run_root / "tasks" / task.task_id
                    seed_code = (task_dir / "fix_code.py").read_text(encoding="utf-8")
                    evo_dir = task_dir / "evosearch"
                    evo_res: EvoSearchResult = self._evo.run(
                        task_spec=task,
                        seed_code=seed_code,
                        library_store=self._library,
                        dev_seeds=self._config.dev_seeds,
                        output_dir=evo_dir,
                    )
                    evo_heldout = self._evaluator.evaluate_program(
                        task_spec=task,
                        program_source=evo_res.best_code,
                        seeds=self._config.heldout_seeds,
                        partition="heldout",
                        output_root=evo_dir / "validation",
                        library_store=self._library,
                        record_keyframes=False,
                    )
                    rec.evosearch_heldout_pass_rate = evo_heldout.pass_rate
                    evosearch_task_ids.append(task.task_id)
            self._save_state_atomic(records, initial_hash=initial_hash)
            self._write_progress(records)

        report = CampaignReport(
            run_root=self._run_root,
            seeding_audit=seeding_audit,
            environment_sha256=env_sha,
            initial_library_hash=initial_hash,
            final_library_hash=self._library.library_hash,
            task_records=tuple(records[t.task_id] for t in tasks),
            promoted_executable_skills=tuple(
                s.skill_id for s in self._library.list_promoted_executables()
            ),
            promoted_playbook_entries=tuple(
                p.entry_id for p in self._library.list_promoted_playbooks()
            ),
            rerun_task_ids=tuple(rerun_task_ids),
            evosearch_task_ids=tuple(evosearch_task_ids),
            curation_log=tuple(curation_log),
        )
        (self._run_root / "campaign_report.json").write_text(
            json.dumps(report.as_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return report

    def _save_state_atomic(
        self,
        records: dict[str, TaskCampaignRecord],
        *,
        initial_hash: str,
    ) -> None:
        state = {
            "schema_version": 1,
            "initial_library_hash": initial_hash,
            "current_library_hash": self._library.library_hash,
            "covered_capabilities": sorted(self._scheduler._covered_capabilities),
            "tasks": {tid: rec.as_dict() for tid, rec in records.items()},
        }
        target = self._run_root / "campaign_state.json"
        tmp = self._run_root / "campaign_state.json.tmp"
        tmp.write_text(
            json.dumps(state, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)

    def _write_progress(self, records: dict[str, TaskCampaignRecord]) -> None:
        lines = [
            f"# RSI Campaign Progress (library_hash=`{self._library.library_hash}`)",
            "",
            "| Task | Status | Skills | Dev | Unseen | Heldout | Rerun | EvoSearch | Best |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rec in records.values():
            rerun_s = "-" if rec.rerun_heldout_pass_rate is None else f"{rec.rerun_heldout_pass_rate:.0%}"
            evo_s = "-" if rec.evosearch_heldout_pass_rate is None else f"{rec.evosearch_heldout_pass_rate:.0%}"
            lines.append(
                f"| `{rec.task_id}` | {rec.status} | {rec.skill_status} | "
                f"{rec.dev_pass_rate:.0%} | {rec.unseen_pass_rate:.0%} | "
                f"{rec.heldout_pass_rate:.0%} | {rerun_s} | {evo_s} | **{rec.best_heldout_rate:.0%}** |"
            )
        lines.append("")
        (self._run_root / "progress.md").write_text("\n".join(lines), encoding="utf-8")


def _record_from_dict(data: dict[str, Any]) -> TaskCampaignRecord:
    return TaskCampaignRecord(
        task_id=str(data["task_id"]),
        status=str(data.get("status", "pending")),
        skill_status=str(data.get("skill_status", "none")),
        library_hash_at_run=str(data.get("library_hash_at_run", "")),
        dev_pass_rate=float(data.get("dev_pass_rate", 0.0)),
        unseen_pass_rate=float(data.get("unseen_pass_rate", 0.0)),
        heldout_pass_rate=float(data.get("heldout_pass_rate", 0.0)),
        overfit_warning=bool(data.get("overfit_warning", False)),
        rerun_heldout_pass_rate=data.get("rerun_heldout_pass_rate"),
        rerun_library_hash=data.get("rerun_library_hash"),
        harmful_library_regression=bool(data.get("harmful_library_regression", False)),
        evosearch_heldout_pass_rate=data.get("evosearch_heldout_pass_rate"),
        promoted_skills=list(data.get("promoted_skills") or []),
    )


__all__ = [
    "CampaignConfig",
    "CampaignOrchestrator",
    "CampaignReport",
    "CurriculumDecision",
    "CurriculumScheduler",
    "TaskCampaignRecord",
]
