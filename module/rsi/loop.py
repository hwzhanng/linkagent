"""Three-role ASPIRE RSI loop: Proposer -> Blind Verifier -> Coordinator Curator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from module.skills.library import (
    SkillLibraryStore,
    SkillPromotionError,
    SkillReport,
    VerificationReport,
    VerificationVerdict,
)
from proto.greenhouse import GreenhouseTaskSpec
from .evaluator import BatchEvalResult, SplitEvaluator, check_overfitting
from .strategy import ProposerStrategy, VerifierStrategy


_SEED_NUM_PATTERN = re.compile(r"\bseed[s]?\s*#?\d+(?:\s*[,/-]\s*\d+)*\b", re.IGNORECASE)
_LOCAL_REF_PATTERN = re.compile(r"(?:findings\.md|fix_code\.py|skill_report\.json|/[^\s`]+)")


@dataclass(frozen=True, slots=True)
class Stage1Result:
    task_id: str
    task_dir: Path
    fix_code_path: Path
    best_code: str
    dev_result: BatchEvalResult
    unseen_result: BatchEvalResult
    overfit_warning: bool
    overfit_gap: float
    skill_report: SkillReport
    iterations_used: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_dir": str(self.task_dir),
            "fix_code_path": str(self.fix_code_path),
            "dev_pass_rate": round(self.dev_result.pass_rate, 4),
            "unseen_pass_rate": round(self.unseen_result.pass_rate, 4),
            "overfit_warning": self.overfit_warning,
            "overfit_gap": self.overfit_gap,
            "iterations_used": self.iterations_used,
            "has_proposals": self.skill_report.has_proposals,
        }


@dataclass(frozen=True, slots=True)
class CurationSummary:
    task_id: str
    grades_applied: tuple[tuple[str, str], ...]
    promoted_executable_ids: tuple[str, ...]
    promoted_playbook_ids: tuple[str, ...]
    applied_edit_ids: tuple[str, ...] = ()
    rejected_reasons: tuple[str, ...] = ()
    library_hash_before: str = ""
    library_hash_after: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "grades_applied": [list(pair) for pair in self.grades_applied],
            "promoted_executable_ids": list(self.promoted_executable_ids),
            "promoted_playbook_ids": list(self.promoted_playbook_ids),
            "applied_edit_ids": list(self.applied_edit_ids),
            "rejected_reasons": list(self.rejected_reasons),
            "library_hash_before": self.library_hash_before,
            "library_hash_after": self.library_hash_after,
        }


class ProposerRunner:
    """Stage 1 worker: explore, iterate by failure mode on dev_seeds, check unseen_seeds once."""

    def __init__(
        self,
        *,
        evaluator: SplitEvaluator,
        strategy: ProposerStrategy,
        max_debug_rounds: int = 4,
        dev_target_rate: float = 0.90,
        overfit_max_gap: float = 0.25,
    ) -> None:
        self._evaluator = evaluator
        self._strategy = strategy
        self._max_debug_rounds = max(1, int(max_debug_rounds))
        self._dev_target_rate = float(dev_target_rate)
        self._overfit_max_gap = float(overfit_max_gap)

    def run_task(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        task_dir: Path,
        library_store: SkillLibraryStore,
        dev_seeds: Sequence[int],
        unseen_seeds: Sequence[int],
    ) -> Stage1Result:
        code_dir = task_dir / "code"
        debug_dir = task_dir / "debug"
        code_dir.mkdir(parents=True, exist_ok=True)
        debug_dir.mkdir(parents=True, exist_ok=True)

        changelog_lines: list[str] = []
        consulted_all: list[str] = []

        # Stage 0: Benign one-seed exploration probe -> task_analysis.md (ASPIRE task-exploration.md)
        explore_context = self._run_stage0_exploration(
            task_spec=task_spec,
            task_dir=task_dir,
            library_store=library_store,
            probe_seed=dev_seeds[0],
        )

        # Version 00: initial program
        cand = self._strategy.propose_initial(
            task_spec=task_spec,
            library_store=library_store,
            explore_context=explore_context,
        )
        consulted_all.extend(cand.consulted_skill_ids)
        (code_dir / "v00_initial.py").write_text(cand.program_code, encoding="utf-8")
        changelog_lines.append(f"- v00: {cand.changelog_note}")

        best_code = cand.program_code
        best_dev = self._evaluator.evaluate_program(
            task_spec=task_spec,
            program_source=cand.program_code,
            seeds=dev_seeds,
            partition="dev",
            output_root=debug_dir / "v00",
            library_store=library_store,
        )
        current_code = cand.program_code
        current_dev = best_dev
        iterations = 1

        # Iterative debugging by failure mode on ALL dev_seeds
        for idx in range(1, self._max_debug_rounds):
            if best_dev.pass_rate >= self._dev_target_rate and best_dev.non_privileged_audit_ok:
                break
            refined = self._strategy.refine_from_failures(
                task_spec=task_spec,
                library_store=library_store,
                previous_code=current_code,
                eval_result=current_dev,
                iteration=idx,
            )
            consulted_all.extend(refined.consulted_skill_ids)
            (code_dir / f"v{idx:02d}_attempt.py").write_text(
                refined.program_code, encoding="utf-8"
            )
            changelog_lines.append(f"- v{idx:02d}: {refined.changelog_note}")

            dev_eval = self._evaluator.evaluate_program(
                task_spec=task_spec,
                program_source=refined.program_code,
                seeds=dev_seeds,
                partition="dev",
                output_root=debug_dir / f"v{idx:02d}",
                library_store=library_store,
            )
            iterations += 1
            current_code = refined.program_code
            current_dev = dev_eval

            if dev_eval.non_privileged_audit_ok and (
                (dev_eval.pass_rate > best_dev.pass_rate)
                or (
                    dev_eval.pass_rate == best_dev.pass_rate
                    and dev_eval.mean_steps < best_dev.mean_steps
                )
            ):
                best_code = refined.program_code
                best_dev = dev_eval

        (code_dir / "CHANGELOG.md").write_text(
            "\n".join(changelog_lines) + "\n", encoding="utf-8"
        )
        fix_code_path = task_dir / "fix_code.py"
        fix_code_path.write_text(best_code, encoding="utf-8")

        # Measure selected program ONCE on unseen_seeds (overfitting check, never tuned on!)
        unseen_eval = self._evaluator.evaluate_program(
            task_spec=task_spec,
            program_source=best_code,
            seeds=unseen_seeds,
            partition="unseen",
            output_root=debug_dir / "unseen_check",
            library_store=library_store,
            record_keyframes=False,
        )
        overfit_warning, gap = check_overfitting(
            best_dev, unseen_eval, max_gap=self._overfit_max_gap
        )

        # Deduplicate consulted skill IDs preserving order
        seen_ids: set[str] = set()
        unique_consulted = [
            s for s in consulted_all if not (s in seen_ids or seen_ids.add(s))
        ]
        skill_report = self._strategy.finalize_skill_report(
            task_spec=task_spec,
            library_store=library_store,
            best_code=best_code,
            dev_result=best_dev,
            unseen_result=unseen_eval,
            consulted_skill_ids=unique_consulted,
        )

        (task_dir / "skill_report.json").write_text(
            json.dumps(skill_report.as_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        findings = (
            f"# Findings: {task_spec.task_id}\n\n"
            f"- Non-privileged API audit: {'PASS' if best_dev.non_privileged_audit_ok else 'QUARANTINED'}\n"
            f"- Dev pass rate: {best_dev.pass_count}/{best_dev.total_count} ({best_dev.pass_rate:.1%})\n"
            f"- Unseen-check pass rate: {unseen_eval.pass_count}/{unseen_eval.total_count} ({unseen_eval.pass_rate:.1%})\n"
            f"- Overfitting warning: {overfit_warning} (gap={gap:.2%})\n"
            f"- Iterations: {iterations}\n"
            f"- Proposed executable skills: {[s.skill_id for s in skill_report.proposed_executable_skills]}\n"
            f"- Proposed playbook entries: {[p.entry_id for p in skill_report.proposed_playbook_entries]}\n"
        )
        (task_dir / "findings.md").write_text(findings, encoding="utf-8")

        return Stage1Result(
            task_id=task_spec.task_id,
            task_dir=task_dir,
            fix_code_path=fix_code_path,
            best_code=best_code,
            dev_result=best_dev,
            unseen_result=unseen_eval,
            overfit_warning=overfit_warning,
            overfit_gap=gap,
            skill_report=skill_report,
            iterations_used=iterations,
        )

    def _run_stage0_exploration(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        task_dir: Path,
        library_store: SkillLibraryStore,
        probe_seed: int,
    ) -> dict[str, Any]:
        """Run a non-destructive read-only scene snapshot on dev_seeds[0] (ASPIRE Stage 0)."""

        probe_code = (
            "ctx = get_task_context()\n"
            "zones = list_zones()\n"
            "robot = get_robot_state()\n"
            "first_zone = ctx['target_zones'][0]\n"
            "navigate_to_zone(first_zone, bay_index=2)\n"
            "sample_scan = scan_zone(first_zone, min_ripeness=0.0, max_results=6)\n"
            "navigate_to_workbench()\n"
            "wb = inspect_workbench()\n"
            "result = {\n"
            "    'task_language': ctx['description'],\n"
            "    'zones': zones.get('zones', []),\n"
            "    'bays_per_zone': zones.get('bays_per_zone'),\n"
            "    'initial_location': robot.get('location'),\n"
            "    'sample_tomato_count_in_view': sample_scan.get('total_matching_in_view', 0),\n"
            "    'sample_tomatoes': sample_scan.get('tomatoes', [])[:3],\n"
            "    'workbench_bins': [b['bin_id'] for b in wb.get('bins', [])],\n"
            "}\n"
        )
        probe_eval = self._evaluator.evaluate_program(
            task_spec=task_spec,
            program_source=probe_code,
            seeds=(probe_seed,),
            partition="dev",
            output_root=task_dir / "debug" / "explore",
            library_store=library_store,
            record_keyframes=True,
        )
        summary: dict[str, Any] = {
            "task_id": task_spec.task_id,
            "target_zones": list(task_spec.target_zones),
            "required_grades": list(task_spec.required_grades),
            "max_steps": task_spec.max_steps,
            "probe_steps_used": probe_eval.outcomes[0].steps_used if probe_eval.outcomes else 0,
            "probe_keyframes": list(probe_eval.sample_keyframe_refs),
        }
        analysis_md = (
            f"# Initial Task Analysis: {task_spec.task_id}\n\n"
            f"- Authoritative description: {task_spec.description}\n"
            f"- Family / goal_type: `{task_spec.family}` / `{task_spec.goal_type}`\n"
            f"- Target zones: {list(task_spec.target_zones)}\n"
            f"- Target count & grades: {task_spec.target_count} × {list(task_spec.required_grades)}\n"
            f"- Step budget ceiling: {task_spec.max_steps}\n"
            f"- Provisional note: derived from one development probe; verify across all dev seeds.\n"
        )
        (task_dir / "task_analysis.md").write_text(analysis_md, encoding="utf-8")
        return summary


def sanitize_proposal_for_verifier(report: SkillReport) -> tuple[str, str]:
    """Strip seed numbers and proposer file references before blind verification."""

    lines: list[str] = [
        f"# Proposed Skills for Verification (task={report.task_id})",
        "",
    ]
    for skill in report.proposed_executable_skills:
        lines.append(f"### Executable Skill: `{skill.skill_id}`")
        lines.append(f"- Description: {_scrub_text(skill.description)}")
        lines.append(f"- Trigger: {_scrub_text(skill.trigger)}")
        if skill.precondition_code.strip():
            lines.append(f"- Precondition: `{skill.precondition_code.strip()}`")
        if skill.depends_on_skills:
            lines.append(f"- Depends on promoted skills: {list(skill.depends_on_skills)}")
        lines.append(f"- Parameters schema: `{json.dumps(dict(skill.parameters_schema), sort_keys=True)}`")
        if skill.evidence:
            lines.append(f"- Claimed evidence: {'; '.join(_scrub_text(e) for e in skill.evidence)}")
        lines.append("")
        lines.append("```python")
        lines.append(skill.code.strip())
        lines.append("```")
        lines.append("")

    for pb in report.proposed_playbook_entries:
        lines.append(f"### Playbook Entry: `{pb.entry_id}` (topic={pb.topic})")
        lines.append(f"- Title: {_scrub_text(pb.title)}")
        lines.append(f"- Trigger: {_scrub_text(pb.trigger)}")
        lines.append(f"- Why: {_scrub_text(pb.why_it_works)}")
        lines.append("")
        lines.append("```python")
        lines.append(pb.snippet.strip())
        lines.append("```")
        lines.append("")

    for edit in report.proposed_edits:
        lines.append(f"### Skill Edit ({edit.target_kind}): `{edit.target_id}`")
        lines.append(f"- Reason: {_scrub_text(edit.reason)}")
        if edit.updated_trigger is not None:
            lines.append(f"- Updated trigger: {_scrub_text(edit.updated_trigger)}")
        if edit.updated_precondition_code is not None:
            lines.append(f"- Updated precondition: `{edit.updated_precondition_code.strip()}`")
        if edit.updated_code_or_snippet is not None:
            lines.append("")
            lines.append("```python")
            lines.append(edit.updated_code_or_snippet.strip())
            lines.append("```")
        lines.append("")

    text = "\n".join(lines)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return text, digest


class BlindVerifierRunner:
    """Isolated blind verifier that tests whether proposed skills actually transmit."""

    def __init__(
        self,
        *,
        evaluator: SplitEvaluator,
        strategy: VerifierStrategy,
        max_attempts: int = 2,
        verify_pass_threshold: float = 0.80,
    ) -> None:
        self._evaluator = evaluator
        self._strategy = strategy
        self._max_attempts = max(1, int(max_attempts))
        self._verify_pass_threshold = float(verify_pass_threshold)

    def verify_proposals(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        skill_report: SkillReport,
        library_store: SkillLibraryStore,
        verify_dir: Path,
        verify_seeds: Sequence[int],
    ) -> VerificationReport:
        verify_dir.mkdir(parents=True, exist_ok=True)
        sanitized_md, proposal_digest = sanitize_proposal_for_verifier(skill_report)
        (verify_dir / "proposed_skills.md").write_text(sanitized_md, encoding="utf-8")

        library_brief = library_store.render_agent_brief()
        prev_failures = ()
        best_eval: BatchEvalResult | None = None
        attempts_used = 0

        for attempt in range(1, self._max_attempts + 1):
            attempts_used = attempt
            code = self._strategy.synthesize_from_proposal(
                task_spec=task_spec,
                library_brief=library_brief,
                sanitized_proposal_markdown=sanitized_md,
                attempt=attempt,
                previous_failures=prev_failures,
            )
            (verify_dir / f"attempt_{attempt:02d}.py").write_text(code, encoding="utf-8")
            ev = self._evaluator.evaluate_program(
                task_spec=task_spec,
                program_source=code,
                seeds=verify_seeds,
                partition="verify",
                output_root=verify_dir / f"eval_attempt_{attempt:02d}",
                library_store=library_store,
                record_keyframes=False,
            )
            if best_eval is None or ev.pass_rate > best_eval.pass_rate:
                best_eval = ev
            if not ev.non_privileged_audit_ok:
                report = VerificationReport(
                    report_id=f"ver-{task_spec.task_id}-{proposal_digest[:8]}",
                    task_id=task_spec.task_id,
                    proposal_digest=proposal_digest,
                    verdict=VerificationVerdict.VOID,
                    attempts_used=attempts_used,
                    passed_seeds=0,
                    total_seeds=len(verify_seeds),
                    reading_rules_ok=False,
                    gaps=ev.audit_issues,
                    verifier_workspace=str(verify_dir),
                )
                self._write_report(verify_dir, report)
                return report
            if ev.pass_rate >= self._verify_pass_threshold:
                report = VerificationReport(
                    report_id=f"ver-{task_spec.task_id}-{proposal_digest[:8]}",
                    task_id=task_spec.task_id,
                    proposal_digest=proposal_digest,
                    verdict=VerificationVerdict.VERIFIED,
                    attempts_used=attempts_used,
                    passed_seeds=ev.pass_count,
                    total_seeds=ev.total_count,
                    reading_rules_ok=True,
                    gaps=(),
                    verifier_workspace=str(verify_dir),
                )
                self._write_report(verify_dir, report)
                return report
            prev_failures = ev.failure_clusters

        assert best_eval is not None
        gaps = tuple(
            f"{c.detail_code} ({c.count} seeds, prim={c.failing_primitive})"
            for c in best_eval.failure_clusters
        ) or ("verifier could not reproduce target pass rate from proposed skills",)
        report = VerificationReport(
            report_id=f"ver-{task_spec.task_id}-{proposal_digest[:8]}",
            task_id=task_spec.task_id,
            proposal_digest=proposal_digest,
            verdict=VerificationVerdict.REFUTED,
            attempts_used=attempts_used,
            passed_seeds=best_eval.pass_count,
            total_seeds=best_eval.total_count,
            reading_rules_ok=True,
            gaps=gaps,
            verifier_workspace=str(verify_dir),
        )
        self._write_report(verify_dir, report)
        return report

    @staticmethod
    def _write_report(verify_dir: Path, report: VerificationReport) -> None:
        (verify_dir / "verification_report.json").write_text(
            json.dumps(report.as_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


class SkillCurator:
    """Coordinator-exclusive write gate: repairs grades first, then promotes verified skills."""

    def __init__(self, library_store: SkillLibraryStore) -> None:
        self._store = library_store

    def apply_grades_first(self, report: SkillReport) -> tuple[tuple[str, str], ...]:
        """ASPIRE Rule 6a: repair WRONG/MISLEADING entries before dispatching more work."""

        actions: list[tuple[str, str]] = []
        # Process WRONG before MISLEADING before USEFUL
        priority = {"wrong": 0, "misleading": 1, "useful": 2, "not_applicable": 3}
        ordered = sorted(report.grades, key=lambda g: priority.get(g.grade.value, 9))
        for grade in ordered:
            outcome = self._store.apply_grade(grade)
            actions.append((f"{grade.target_kind}:{grade.target_id}", outcome))
        return tuple(actions)

    def curate_after_verification(
        self,
        *,
        report: SkillReport,
        verification: VerificationReport | None,
        overfit_warning: bool = False,
        grades_already_applied: tuple[tuple[str, str], ...] = (),
    ) -> CurationSummary:
        hash_before = self._store.library_hash
        grades_applied = (
            grades_already_applied
            if grades_already_applied
            else self.apply_grades_first(report)
        )
        promoted_execs: list[str] = []
        promoted_pbs: list[str] = []
        applied_edits: list[str] = []
        rejected: list[str] = []

        if not report.has_proposals:
            return CurationSummary(
                task_id=report.task_id,
                grades_applied=grades_applied,
                promoted_executable_ids=(),
                promoted_playbook_ids=(),
                applied_edit_ids=(),
                rejected_reasons=(),
                library_hash_before=hash_before,
                library_hash_after=self._store.library_hash,
            )

        if overfit_warning:
            rejected.append(
                "proposals withheld: proposer solution flagged as overfitted on dev vs unseen split"
            )
            return CurationSummary(
                task_id=report.task_id,
                grades_applied=grades_applied,
                promoted_executable_ids=(),
                promoted_playbook_ids=(),
                applied_edit_ids=(),
                rejected_reasons=tuple(rejected),
                library_hash_before=hash_before,
                library_hash_after=self._store.library_hash,
            )

        if verification is None or verification.verdict is not VerificationVerdict.VERIFIED:
            verdict_str = "missing" if verification is None else verification.verdict.value
            gaps_str = "" if verification is None else f" gaps={list(verification.gaps)}"
            rejected.append(f"blind verifier did not approve ({verdict_str}){gaps_str}")
            return CurationSummary(
                task_id=report.task_id,
                grades_applied=grades_applied,
                promoted_executable_ids=(),
                promoted_playbook_ids=(),
                applied_edit_ids=(),
                rejected_reasons=tuple(rejected),
                library_hash_before=hash_before,
                library_hash_after=self._store.library_hash,
            )

        for skill in report.proposed_executable_skills:
            try:
                self._store.promote_executable_skill(skill, verification=verification)
                promoted_execs.append(skill.skill_id)
            except SkillPromotionError as exc:
                rejected.append(str(exc))

        for pb in report.proposed_playbook_entries:
            try:
                self._store.promote_playbook_entry(pb, verification=verification)
                promoted_pbs.append(pb.entry_id)
            except SkillPromotionError as exc:
                rejected.append(str(exc))

        for edit in report.proposed_edits:
            try:
                self._store.apply_verified_edit(edit, verification=verification)
                applied_edits.append(f"{edit.target_kind}:{edit.target_id}")
            except SkillPromotionError as exc:
                rejected.append(str(exc))

        return CurationSummary(
            task_id=report.task_id,
            grades_applied=grades_applied,
            promoted_executable_ids=tuple(promoted_execs),
            promoted_playbook_ids=tuple(promoted_pbs),
            applied_edit_ids=tuple(applied_edits),
            rejected_reasons=tuple(rejected),
            library_hash_before=hash_before,
            library_hash_after=self._store.library_hash,
        )


def _scrub_text(text: str) -> str:
    cleaned = _SEED_NUM_PATTERN.sub("[seeds scrubbed]", text)
    cleaned = _LOCAL_REF_PATTERN.sub("[redacted_path]", cleaned)
    return cleaned


__all__ = [
    "BlindVerifierRunner",
    "CurationSummary",
    "ProposerRunner",
    "SkillCurator",
    "Stage1Result",
    "sanitize_proposal_for_verifier",
]
