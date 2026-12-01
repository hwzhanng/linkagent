"""Pluggable Proposer and Blind Verifier strategies (LLM-backed + offline diagnostic)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any, Protocol, runtime_checkable

from module.agent import BaseChatModel
from module.skills.library import (
    ExecutableSkillEntry,
    MisfitKind,
    PlaybookEntry,
    SkillEditProposal,
    SkillGrade,
    SkillGradeRecord,
    SkillLibraryStore,
    SkillProvenance,
    SkillReport,
)
from module.skills.sandbox import SkillProgramValidator
from proto.greenhouse import GreenhouseTaskSpec
from .artifacts import FailureCluster
from .evaluator import BatchEvalResult


@dataclass(frozen=True, slots=True)
class CandidateIterationOutput:
    """One program revision produced by a ProposerStrategy."""

    program_code: str
    changelog_note: str
    consulted_skill_ids: tuple[str, ...] = ()


@runtime_checkable
class ProposerStrategy(Protocol):
    """Generates initial/debugged programs and a final SkillReport from dev diagnostics."""

    def propose_initial(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        explore_context: Mapping[str, Any] | None = None,
    ) -> CandidateIterationOutput: ...

    def refine_from_failures(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        previous_code: str,
        eval_result: BatchEvalResult,
        iteration: int,
    ) -> CandidateIterationOutput: ...

    def finalize_skill_report(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        best_code: str,
        dev_result: BatchEvalResult,
        unseen_result: BatchEvalResult,
        consulted_skill_ids: Sequence[str],
    ) -> SkillReport: ...


@runtime_checkable
class VerifierStrategy(Protocol):
    """Blind Verifier strategy: receives ONLY library + sanitized proposal, never proposer code."""

    def synthesize_from_proposal(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_brief: str,
        sanitized_proposal_markdown: str,
        attempt: int,
        previous_failures: Sequence[FailureCluster],
    ) -> str: ...


# =============================================================================
# 1. LLM-backed Strategies (work with OpenAIChatCompletions / Ark / VLM models)
# =============================================================================


class LlmProposerStrategy:
    """Proposer driven by any ``BaseChatModel`` with JSON/AST self-repair and VLM keyframes."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        allowed_primitives: Sequence[str],
        include_keyframes: bool = True,
        max_format_retries: int = 2,
    ) -> None:
        self._model = model
        self._allowed_primitives = tuple(sorted(allowed_primitives))
        self._include_keyframes = include_keyframes
        self._max_format_retries = max(0, int(max_format_retries))
        self._validator = SkillProgramValidator()

    def propose_initial(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        explore_context: Mapping[str, Any] | None = None,
    ) -> CandidateIterationOutput:
        explore_txt = (
            ""
            if not explore_context
            else f"\nStage-0 initial scene probe (treat as provisional hypothesis, never hardcode coords):\n"
            f"{json.dumps(dict(explore_context), ensure_ascii=False)}\n"
        )
        prompt = (
            "You are a Robotics Skill Proposer in an ASPIRE-style RSI loop.\n"
            "Write a restricted Python program (only `import math`, no dunders, no privileged state) "
            "that solves the greenhouse task and assigns a summary dict to `result`.\n"
            f"Allowed primitives: {', '.join(self._allowed_primitives)}\n"
            f"Task: {json.dumps(task_spec.as_dict(), ensure_ascii=False)}\n"
            f"{explore_txt}\n"
            f"{library_store.render_agent_brief()}\n\n"
            'Respond ONLY with JSON: {"program_code": "...", "changelog_note": "...", '
            '"consulted_skill_ids": ["..."]}'
        )
        data = _invoke_json_with_repair(
            self._model,
            initial_user_message={"role": "user", "content": prompt},
            required_code_key="program_code",
            validator=self._validator,
            max_retries=self._max_format_retries,
        )
        return CandidateIterationOutput(
            program_code=str(data["program_code"]),
            changelog_note=str(data.get("changelog_note", "v00 initial")),
            consulted_skill_ids=tuple(data.get("consulted_skill_ids") or ()),
        )

    def refine_from_failures(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        previous_code: str,
        eval_result: BatchEvalResult,
        iteration: int,
    ) -> CandidateIterationOutput:
        clusters = [c.as_dict() for c in eval_result.failure_clusters]
        traces_txt = (
            ""
            if not eval_result.sample_failed_traces
            else f"\nRepresentative failed call traces (seed-scrubbed):\n"
            f"{json.dumps(list(eval_result.sample_failed_traces), ensure_ascii=False)}\n"
        )
        prompt = (
            f"Iteration {iteration}: debug by FAILURE MODE (never hardcode seed IDs or coordinates).\n"
            f"Current dev pass rate: {eval_result.pass_count}/{eval_result.total_count} "
            f"(mean steps: {eval_result.mean_steps:.1f}/{task_spec.max_steps}).\n"
            f"Failure clusters: {json.dumps(clusters, ensure_ascii=False)}\n"
            f"{traces_txt}"
            f"Previous code:\n```python\n{previous_code}\n```\n\n"
            f"{library_store.render_agent_brief()}\n\n"
            'Respond ONLY with JSON: {"program_code": "...", "changelog_note": "...", '
            '"consulted_skill_ids": ["..."]}'
        )
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if self._include_keyframes and eval_result.sample_keyframe_refs:
            user_msg["image_refs"] = list(eval_result.sample_keyframe_refs)
        data = _invoke_json_with_repair(
            self._model,
            initial_user_message=user_msg,
            required_code_key="program_code",
            validator=self._validator,
            max_retries=self._max_format_retries,
        )
        return CandidateIterationOutput(
            program_code=str(data["program_code"]),
            changelog_note=str(data.get("changelog_note", f"v{iteration:02d} refine")),
            consulted_skill_ids=tuple(data.get("consulted_skill_ids") or ()),
        )

    def finalize_skill_report(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        best_code: str,
        dev_result: BatchEvalResult,
        unseen_result: BatchEvalResult,
        consulted_skill_ids: Sequence[str],
    ) -> SkillReport:
        prompt = (
            "Distill reusable skills and grade every consulted skill from this task.\n"
            "Rules: NEVER mention specific seed numbers; executable skills must define `def run(...)` "
            "matching `parameters_schema`; playbook entries must be concise (<400 words) State-Now.\n"
            f"Task: {task_spec.task_id} ({task_spec.description})\n"
            f"Dev pass: {dev_result.pass_count}/{dev_result.total_count}; "
            f"Unseen pass: {unseen_result.pass_count}/{unseen_result.total_count}\n"
            f"Consulted skills: {list(consulted_skill_ids)}\n"
            f"Selected code:\n```python\n{best_code}\n```\n\n"
            'Respond ONLY with JSON matching {"grades": [...], '
            '"proposed_executable_skills": [...], "proposed_playbook_entries": [...], '
            '"proposed_edits": [...]}'
        )
        data = _invoke_json_with_repair(
            self._model,
            initial_user_message={"role": "user", "content": prompt},
            required_code_key=None,
            validator=self._validator,
            max_retries=self._max_format_retries,
        )
        grades = tuple(
            SkillGradeRecord(
                target_kind=str(g["target_kind"]),
                target_id=str(g["target_id"]),
                grade=SkillGrade(g["grade"]),
                task_id=task_spec.task_id,
                note=str(g.get("note", "")),
                misfit_kind=(
                    None if not g.get("misfit_kind") else MisfitKind(g["misfit_kind"])
                ),
                suggested_precondition=str(g.get("suggested_precondition", "")),
                suggested_trigger=str(g.get("suggested_trigger", "")),
            )
            for g in (data.get("grades") or ())
        )
        prov = SkillProvenance(
            source_task_id=task_spec.task_id,
            dev_pass_rate=dev_result.pass_rate,
            unseen_pass_rate=unseen_result.pass_rate,
            library_hash=library_store.library_hash,
        )
        execs = tuple(
            ExecutableSkillEntry.from_dict({**e, "provenance": prov.as_dict()})
            for e in (data.get("proposed_executable_skills") or ())
        )
        pbs = tuple(
            PlaybookEntry.from_dict({**p, "provenance": prov.as_dict()})
            for p in (data.get("proposed_playbook_entries") or ())
        )
        edits = tuple(
            SkillEditProposal.from_dict(ed)
            for ed in (data.get("proposed_edits") or ())
        )
        return SkillReport(
            task_id=task_spec.task_id,
            library_hash=library_store.library_hash,
            grades=grades,
            proposed_executable_skills=execs,
            proposed_playbook_entries=pbs,
            proposed_edits=edits,
        )


class LlmBlindVerifierStrategy:
    """Blind Verifier powered by ``BaseChatModel`` with strict proposer isolation & self-repair."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        allowed_primitives: Sequence[str],
        max_format_retries: int = 2,
    ) -> None:
        self._model = model
        self._allowed_primitives = tuple(sorted(allowed_primitives))
        self._max_format_retries = max(0, int(max_format_retries))
        self._validator = SkillProgramValidator()

    def synthesize_from_proposal(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_brief: str,
        sanitized_proposal_markdown: str,
        attempt: int,
        previous_failures: Sequence[FailureCluster],
    ) -> str:
        fail_text = (
            ""
            if not previous_failures
            else f"\nPrevious attempt failure modes: {json.dumps([c.as_dict() for c in previous_failures])}"
        )
        prompt = (
            f"You are an independent BLIND VERIFIER (attempt {attempt}).\n"
            "Reproduce a working program for the task using ONLY the shared skill library and "
            "the proposed skill text below. You have no access to the proposer's code.\n"
            f"Allowed primitives: {', '.join(self._allowed_primitives)}\n"
            f"Task: {json.dumps(task_spec.as_dict(), ensure_ascii=False)}\n\n"
            f"{library_brief}\n\n"
            f"## Proposed Skills Under Test\n{sanitized_proposal_markdown}\n"
            f"{fail_text}\n\n"
            'Respond ONLY with JSON: {"program_code": "..."}'
        )
        data = _invoke_json_with_repair(
            self._model,
            initial_user_message={"role": "user", "content": prompt},
            required_code_key="program_code",
            validator=self._validator,
            max_retries=self._max_format_retries,
        )
        return str(data["program_code"])


# =============================================================================
# 2. Deterministic Diagnostic Strategies (for zero-API local RSI verification!)
# =============================================================================


class DeterministicDiagnosticProposer:
    """Offline diagnostic proposer that learns real greenhouse skills from FailureClusters.

    Intentionally starts with naive programs when the skill library lacks capabilities
    (so early runs genuinely fail with realistic greenhouse errors like ``occluded_target``,
    ``fruit_bruised``, or ``wrong_sorting_bin``), refines purely from ``FailureCluster``
    diagnostics, reuses promoted executable skills once learned, and grades consulted skills.
    """

    def propose_initial(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        explore_context: Mapping[str, Any] | None = None,
    ) -> CandidateIterationOutput:
        del explore_context
        promoted = {s.skill_id for s in library_store.list_promoted_executables()}
        consulted: list[str] = []

        # Reuse promoted executable skills when available!
        if (
            task_spec.goal_type == "locate_ripe"
            and "scan_and_inspect_ripe_cluster" in promoted
        ):
            consulted.append("scan_and_inspect_ripe_cluster")
            code = (
                "ctx = get_task_context()\n"
                "result = scan_and_inspect_ripe_cluster(zone_id=ctx['target_zones'][0])\n"
            )
            return CandidateIterationOutput(code, "v00 reusing promoted scan_and_inspect_ripe_cluster", tuple(consulted))

        if (
            task_spec.goal_type in {"pick_ripe", "pick_occluded"}
            and "pick_tomato_adaptive" in promoted
        ):
            consulted.append("pick_tomato_adaptive")
            code = (
                "ctx = get_task_context()\n"
                "result = pick_tomato_adaptive(zone_id=ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=True)\n"
            )
            return CandidateIterationOutput(code, "v00 reusing promoted pick_tomato_adaptive", tuple(consulted))

        if (
            task_spec.goal_type in {"harvest_and_sort_one", "multi_grade_sort", "batch_harvest_and_sort"}
            and "harvest_and_sort_batch" in promoted
        ):
            consulted.append("harvest_and_sort_batch")
            code = (
                "ctx = get_task_context()\n"
                "result = harvest_and_sort_batch("
                "zones=ctx['target_zones'], "
                "required_grades=ctx['required_grades'], "
                "target_count=ctx['target_count'])\n"
            )
            return CandidateIterationOutput(code, "v00 reusing promoted harvest_and_sort_batch", tuple(consulted))

        # Otherwise start with a naive baseline that deliberately exposes real failure modes
        if task_spec.goal_type == "locate_ripe":
            # Naive v00: scans zone_a without inspecting the cluster -> fails target_not_inspected
            code = (
                "ctx = get_task_context()\n"
                "z = ctx['target_zones'][0]\n"
                "navigate_to_zone(z, bay_index=0)\n"
                "scan = scan_zone(z, min_ripeness=0.80, max_results=16)\n"
                "result = {'scanned': len(scan.get('tomatoes', []))}\n"
            )
            return CandidateIterationOutput(code, "v00 naive scan without cluster inspection", ())

        if task_spec.goal_type == "pick_ripe":
            # Naive v00: uses excessive grip_force=1.25 -> fails fruit_bruised!
            code = (
                "ctx = get_task_context()\n"
                "z = ctx['target_zones'][0]\n"
                "navigate_to_zone(z, bay_index=2)\n"
                "scan = scan_zone(z, min_ripeness=0.80, max_results=20)\n"
                "picked = None\n"
                "for t in scan.get('tomatoes', []):\n"
                "    if not t['observed_defect'] and t['estimated_diameter_mm'] >= 50.0 and t['front_occlusion'] <= 0.55:\n"
                "        navigate_to_zone(z, bay_index=t['bay_index'])\n"
                "        picked = pick_tomato(t['tomato_id'], grip_force=1.25)\n"
                "        break\n"
                "result = {'picked': picked}\n"
            )
            return CandidateIterationOutput(code, "v00 naive high-force front pick", ())

        if task_spec.goal_type == "pick_occluded":
            # Naive v00: picks from default front axis -> fails occluded_target!
            code = (
                "ctx = get_task_context()\n"
                "z = ctx['target_zones'][0]\n"
                "navigate_to_zone(z, bay_index=2)\n"
                "scan = scan_zone(z, min_ripeness=0.80, max_results=20)\n"
                "picked = None\n"
                "for t in scan.get('tomatoes', []):\n"
                "    if not t['observed_defect'] and t['estimated_diameter_mm'] >= 50.0:\n"
                "        navigate_to_zone(z, bay_index=t['bay_index'])\n"
                "        picked = pick_tomato(t['tomato_id'], grip_force=0.75)\n"
                "        break\n"
                "result = {'picked': picked}\n"
            )
            return CandidateIterationOutput(code, "v00 naive front pick on occluded cluster", ())

        # Sorting tasks: naive v00 dumps everything into bin_defect -> silent wrong_sorting_bin!
        if "pick_tomato_adaptive" in promoted:
            consulted.append("pick_tomato_adaptive")
            code = (
                "ctx = get_task_context()\n"
                "p = pick_tomato_adaptive(zone_id=ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=True)\n"
                "navigate_to_workbench()\n"
                "place_in_bin('bin_defect')\n"
                "result = {'picked': p}\n"
            )
        else:
            code = (
                "ctx = get_task_context()\n"
                "z = ctx['target_zones'][0]\n"
                "navigate_to_zone(z, bay_index=2)\n"
                "scan = scan_zone(z, min_ripeness=0.80, max_results=20)\n"
                "for t in scan.get('tomatoes', []):\n"
                "    if not t['observed_defect'] and t['estimated_diameter_mm'] >= 50.0:\n"
                "        navigate_to_zone(z, bay_index=t['bay_index'])\n"
                "        pick_tomato(t['tomato_id'], grip_force=0.75)\n"
                "        break\n"
                "navigate_to_workbench()\n"
                "place_in_bin('bin_defect')\n"
                "result = {'done': True}\n"
            )
        return CandidateIterationOutput(code, "v00 naive sorting into default bin", tuple(consulted))

    def refine_from_failures(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        previous_code: str,
        eval_result: BatchEvalResult,
        iteration: int,
    ) -> CandidateIterationOutput:
        del previous_code
        promoted = {s.skill_id for s in library_store.list_promoted_executables()}
        top_modes = {c.detail_code for c in eval_result.failure_clusters}

        if task_spec.goal_type == "locate_ripe":
            return CandidateIterationOutput(
                program_code=_PROGRAM_LOCATE_RIPE,
                changelog_note=f"v{iteration:02d} fixed {sorted(top_modes)}: scan bays + inspect cluster",
                consulted_skill_ids=(),
            )

        if task_spec.goal_type == "pick_ripe":
            if "scan_and_inspect_ripe_cluster" in promoted:
                return CandidateIterationOutput(
                    program_code=_PROGRAM_PICK_RIPE_WITH_SKILL,
                    changelog_note=f"v{iteration:02d} fixed {sorted(top_modes)}: calibrated grip_force=0.75 + reachability check",
                    consulted_skill_ids=("scan_and_inspect_ripe_cluster",),
                )
            return CandidateIterationOutput(
                program_code=_PROGRAM_PICK_RIPE_STANDALONE,
                changelog_note=f"v{iteration:02d} fixed {sorted(top_modes)}: calibrated grip_force=0.75",
                consulted_skill_ids=(),
            )

        if task_spec.goal_type == "pick_occluded":
            return CandidateIterationOutput(
                program_code=_PROGRAM_PICK_OCCLUDED,
                changelog_note=f"v{iteration:02d} fixed {sorted(top_modes)}: multi-view cluster inspection + angled approach",
                consulted_skill_ids=tuple(
                    s for s in ("scan_and_inspect_ripe_cluster",) if s in promoted
                ),
            )

        if task_spec.goal_type == "harvest_and_sort_one":
            use_pick_skill = "pick_tomato_adaptive" in promoted
            code = (
                _PROGRAM_HARVEST_SORT_ONE_WITH_SKILL
                if use_pick_skill
                else _PROGRAM_HARVEST_SORT_ONE_STANDALONE
            )
            return CandidateIterationOutput(
                program_code=code,
                changelog_note=f"v{iteration:02d} fixed {sorted(top_modes)}: classify ripeness/diameter/defect -> matching bin",
                consulted_skill_ids=("pick_tomato_adaptive",) if use_pick_skill else (),
            )

        # multi_grade_sort / batch_harvest_and_sort
        use_pick = "pick_tomato_adaptive" in promoted
        use_sort = "sort_held_tomato_to_workbench" in promoted
        consulted = tuple(
            s
            for s in ("pick_tomato_adaptive", "sort_held_tomato_to_workbench")
            if s in promoted
        )
        if use_pick and use_sort:
            return CandidateIterationOutput(
                program_code=_PROGRAM_MULTI_SORT_COMPOSITE,
                changelog_note=f"v{iteration:02d} fixed {sorted(top_modes)}: composed pick_tomato_adaptive + sort_held_tomato_to_workbench",
                consulted_skill_ids=consulted,
            )
        return CandidateIterationOutput(
            program_code=_PROGRAM_MULTI_SORT_STANDALONE,
            changelog_note=f"v{iteration:02d} fixed {sorted(top_modes)}: multi-grade harvest and workbench bin classification",
            consulted_skill_ids=consulted,
        )

    def finalize_skill_report(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        best_code: str,
        dev_result: BatchEvalResult,
        unseen_result: BatchEvalResult,
        consulted_skill_ids: Sequence[str],
    ) -> SkillReport:
        del best_code
        promoted = {s.skill_id for s in library_store.list_promoted_executables()}
        grades: list[SkillGradeRecord] = []
        for sid in consulted_skill_ids:
            if sid in promoted:
                grades.append(
                    SkillGradeRecord(
                        target_kind="executable",
                        target_id=sid,
                        grade=(
                            SkillGrade.USEFUL
                            if dev_result.pass_rate >= 0.8
                            else SkillGrade.MISLEADING
                        ),
                        task_id=task_spec.task_id,
                        note=f"dev={dev_result.pass_count}/{dev_result.total_count}",
                        misfit_kind=None if dev_result.pass_rate >= 0.8 else MisfitKind.LOUD,
                    )
                )

        prov = SkillProvenance(
            source_task_id=task_spec.task_id,
            dev_pass_rate=dev_result.pass_rate,
            unseen_pass_rate=unseen_result.pass_rate,
            library_hash=library_store.library_hash,
        )
        proposed_execs: list[ExecutableSkillEntry] = []
        proposed_pbs: list[PlaybookEntry] = []

        if dev_result.pass_rate < 0.8:
            return SkillReport(
                task_id=task_spec.task_id,
                library_hash=library_store.library_hash,
                grades=tuple(grades),
            )

        ev = (
            f"{task_spec.task_id}: dev={dev_result.pass_count}/{dev_result.total_count}, "
            f"unseen={unseen_result.pass_count}/{unseen_result.total_count}",
        )

        if task_spec.goal_type == "locate_ripe" and "scan_and_inspect_ripe_cluster" not in promoted:
            proposed_execs.append(
                ExecutableSkillEntry(
                    skill_id="scan_and_inspect_ripe_cluster",
                    version=1,
                    description="Navigate to a greenhouse zone, scan for Grade-A ripe tomatoes, and inspect the best cluster.",
                    trigger="Need a verified Grade-A ripe tomato cluster in a large greenhouse zone.",
                    precondition_code="zone_id in list_zones()['zones']",
                    code=_SKILL_SCAN_AND_INSPECT_RIPE,
                    parameters_schema={
                        "type": "object",
                        "properties": {"zone_id": {"type": "string"}},
                        "required": ["zone_id"],
                        "additionalProperties": False,
                    },
                    evidence=ev,
                    provenance=prov,
                )
            )
            proposed_pbs.append(
                PlaybookEntry(
                    entry_id="pb_bounded_zone_scan",
                    topic="perception",
                    title="Filter greenhouse scan by ripeness and inspect cluster",
                    trigger="Scanning a 100+ plant greenhouse zone with limited step budget.",
                    precondition_code="len(list_zones()['zones']) > 0",
                    snippet=(
                        "navigate_to_zone('zone_a', bay_index=2)\n"
                        "scan = scan_zone('zone_a', min_ripeness=0.80, max_results=20)\n"
                    ),
                    why_it_works="Scanning with min_ripeness avoids wasting steps on unripe clusters.",
                    evidence=ev,
                    provenance=prov,
                )
            )
        elif task_spec.goal_type in {"pick_ripe", "pick_occluded"} and "pick_tomato_adaptive" not in promoted:
            proposed_execs.append(
                ExecutableSkillEntry(
                    skill_id="pick_tomato_adaptive",
                    version=1,
                    description="Locate and pick a target-grade tomato with side-view occlusion check, zero-step reachability precheck, and calibrated 0.75 grip force.",
                    trigger="Need to harvest a visible or leaf-occluded tomato without bruising or slipping.",
                    precondition_code="get_robot_state()['holding'] is None",
                    code=_SKILL_PICK_TOMATO_ADAPTIVE,
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "zone_id": {"type": "string"},
                            "desired_grade": {"type": "string"},
                            "allow_occluded": {"type": "boolean"},
                        },
                        "required": ["zone_id"],
                        "additionalProperties": False,
                    },
                    evidence=ev,
                    provenance=prov,
                )
            )
            proposed_pbs.append(
                PlaybookEntry(
                    entry_id="pb_occluded_safe_grasp",
                    topic="grasp",
                    title="Inspect side viewpoint and use 0.75 grip force on ripe fruit",
                    trigger="Tomato front_occlusion > 0.55 or previous attempt hit occluded_target / fruit_bruised.",
                    precondition_code="get_robot_state()['holding'] is None",
                    snippet=(
                        "def inspect_side_and_check(cluster_id, tomato_id, axis):\n"
                        "    info = inspect_cluster(cluster_id, viewpoint='side_left')\n"
                        "    chk = check_reachability(tomato_id, approach_axis=axis)\n"
                        "    return info, chk\n"
                    ),
                    why_it_works="Side viewpoint reveals clear approach axis and 0.75 force prevents slip and bruising.",
                    evidence=ev,
                    provenance=prov,
                )
            )
        elif task_spec.goal_type == "harvest_and_sort_one" and "sort_held_tomato_to_workbench" not in promoted:
            proposed_execs.append(
                ExecutableSkillEntry(
                    skill_id="sort_held_tomato_to_workbench",
                    version=1,
                    description="Carry the currently held tomato to the sorting workbench and place it in the grade-matched bin.",
                    trigger="Robot is holding a harvested tomato that must be sorted at the workbench.",
                    precondition_code="get_robot_state()['holding'] is not None",
                    code=_SKILL_SORT_HELD_TOMATO,
                    parameters_schema={
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                    evidence=ev,
                    provenance=prov,
                )
            )
            proposed_pbs.append(
                PlaybookEntry(
                    entry_id="pb_grade_bin_mapping",
                    topic="sorting",
                    title="Classify held tomato into grade_a / grade_b / defect bin before placing",
                    trigger="Placing any harvested tomato on the sorting workbench.",
                    precondition_code="get_robot_state()['holding'] is not None",
                    snippet=(
                        "st = get_robot_state()['holding']\n"
                        "if st['observed_defect'] or st['estimated_ripeness'] < 0.65:\n"
                        "    target_bin = 'bin_defect'\n"
                    ),
                    why_it_works="Wrong bin placement fails silently; explicit ripeness+diameter+defect thresholds match workbench bins.",
                    evidence=ev,
                    provenance=prov,
                )
            )
        elif (
            task_spec.goal_type in {"multi_grade_sort", "batch_harvest_and_sort"}
            and "harvest_and_sort_batch" not in promoted
            and "pick_tomato_adaptive" in promoted
            and "sort_held_tomato_to_workbench" in promoted
        ):
            proposed_execs.append(
                ExecutableSkillEntry(
                    skill_id="harvest_and_sort_batch",
                    version=1,
                    description="Composite long-horizon skill: iteratively harvest requested tomato grades across zones and sort them onto the workbench.",
                    trigger="Multi-tomato harvest and multi-grade workbench sorting across greenhouse zones.",
                    precondition_code="get_robot_state()['holding'] is None",
                    depends_on_skills=("pick_tomato_adaptive", "sort_held_tomato_to_workbench"),
                    code=_SKILL_HARVEST_AND_SORT_BATCH,
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "zones": {"type": "array", "items": {"type": "string"}},
                            "required_grades": {"type": "array", "items": {"type": "string"}},
                            "target_count": {"type": "integer"},
                        },
                        "required": ["zones", "required_grades", "target_count"],
                        "additionalProperties": False,
                    },
                    evidence=ev,
                    provenance=prov,
                )
            )

        return SkillReport(
            task_id=task_spec.task_id,
            library_hash=library_store.library_hash,
            grades=tuple(grades),
            proposed_executable_skills=tuple(proposed_execs),
            proposed_playbook_entries=tuple(proposed_pbs),
        )


class DeterministicBlindVerifier:
    """Blind Verifier that reconstructs a runnable task program ONLY from sanitized proposal text.

    Because it strictly extracts runnable skill definitions/snippets from
    ``sanitized_proposal_markdown`` without seeing the proposer's ``fix_code.py``,
    an incomplete or broken proposal genuinely FAILS verification (REFUTED), while
    a self-contained proposal genuinely PASSES (VERIFIED)!
    """

    def synthesize_from_proposal(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_brief: str,
        sanitized_proposal_markdown: str,
        attempt: int,
        previous_failures: Sequence[FailureCluster],
    ) -> str:
        del library_brief, attempt, previous_failures
        # Extract proposed executable skill blocks OR edited executable skill blocks
        pattern = re.compile(
            r"### (?:Executable Skill|Skill Edit \(executable\)): `([a-z][a-z0-9_]*)`.*?```python\n(.*?)```",
            re.DOTALL,
        )
        found = pattern.findall(sanitized_proposal_markdown)
        if not found:
            # Proposal gave no executable code -> cannot reproduce -> fail honestly!
            return "result = {'ok': False, 'reason': 'proposal_lacked_runnable_skill'}\n"

        blocks: list[str] = []
        skill_names: list[str] = []
        for skill_id, code in found:
            # Rename def run(...) -> def <skill_id>(...) cleanly so verifier invokes the proposed skill
            renamed = re.sub(r"^def\s+run\s*\(", f"def {skill_id}(", code.strip(), count=1, flags=re.MULTILINE)
            blocks.append(renamed)
            skill_names.append(skill_id)

        driver = _driver_for_verified_skills(task_spec, skill_names)
        return "\n\n".join(blocks) + "\n\n" + driver


def _driver_for_verified_skills(
    task_spec: GreenhouseTaskSpec,
    proposed_names: list[str],
) -> str:
    if "harvest_and_sort_batch" in proposed_names:
        return (
            "ctx = get_task_context()\n"
            "result = harvest_and_sort_batch("
            "zones=ctx['target_zones'], "
            "required_grades=ctx['required_grades'], "
            "target_count=ctx['target_count'])\n"
        )
    if "sort_held_tomato_to_workbench" in proposed_names:
        return (
            "ctx = get_task_context()\n"
            "z = ctx['target_zones'][0]\n"
            "navigate_to_zone(z, bay_index=2)\n"
            "scan = scan_zone(z, min_ripeness=0.80, max_results=24)\n"
            "for t in scan.get('tomatoes', []):\n"
            "    if not t['observed_defect'] and t['estimated_diameter_mm'] >= 50.0:\n"
            "        navigate_to_zone(z, bay_index=t['bay_index'])\n"
            "        insp = inspect_cluster(t['cluster_id'], viewpoint='side_left')\n"
            "        axis = [1.0, 0.0, 0.0]\n"
            "        for m in insp.get('tomatoes', []):\n"
            "            if m['tomato_id'] == t['tomato_id']:\n"
            "                axis = m['recommended_approach_axis']\n"
            "        if pick_tomato(t['tomato_id'], approach_axis=axis, grip_force=0.75)['ok']:\n"
            "            break\n"
            "result = sort_held_tomato_to_workbench()\n"
        )
    if "pick_tomato_adaptive" in proposed_names:
        return (
            "ctx = get_task_context()\n"
            "result = pick_tomato_adaptive(zone_id=ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=True)\n"
        )
    if "scan_and_inspect_ripe_cluster" in proposed_names:
        return (
            "ctx = get_task_context()\n"
            "result = scan_and_inspect_ripe_cluster(zone_id=ctx['target_zones'][0])\n"
        )
    first = proposed_names[0]
    return f"result = {first}()\n"


def _invoke_json_with_repair(
    model: BaseChatModel,
    *,
    initial_user_message: Mapping[str, Any],
    required_code_key: str | None,
    validator: SkillProgramValidator,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Invoke a chat model expecting JSON (+ optional AST-valid code) with bounded self-repair."""

    model.reset()
    transcript: list[dict[str, Any]] = [dict(initial_user_message)]
    last_error = ""
    for attempt in range(max_retries + 1):
        turn = model.invoke(tuple(transcript), ())
        raw_text = str(turn.content)
        transcript.append({"role": "assistant", "content": raw_text})
        try:
            data = _extract_json_object(raw_text)
        except Exception as exc:
            last_error = f"JSON parse error: {exc}"
            if attempt < max_retries:
                transcript.append(
                    {
                        "role": "user",
                        "content": f"Your previous output could not be parsed ({last_error}). "
                        "Return ONLY a single valid JSON object matching the requested schema.",
                    }
                )
                continue
            raise ValueError(last_error) from exc

        if required_code_key is not None:
            code = data.get(required_code_key)
            if not isinstance(code, str) or not code.strip():
                last_error = f"missing non-empty string field {required_code_key!r}"
            else:
                tree, issues = validator.validate_source(code)
                errors = [i for i in issues if i.severity == "error"]
                if tree is not None and not errors:
                    return data
                last_error = "; ".join(f"{e.code}: {e.message}" for e in errors) or "invalid syntax"

            if attempt < max_retries:
                transcript.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your `{required_code_key}` failed sandbox AST validation: {last_error}. "
                            "Fix the code (no forbidden imports, no dunders, no privileged identifiers) "
                            "and return ONLY the repaired JSON object."
                        ),
                    }
                )
                continue
            return data

        return data
    raise ValueError(last_error or "model repair loop exhausted")


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, re.DOTALL)
    raw = fence.group(1) if fence else stripped
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"model response did not contain a JSON object: {stripped[:200]!r}")
    decoded = json.loads(raw[start : end + 1])
    if not isinstance(decoded, dict):
        raise ValueError("decoded JSON response must be an object")
    return decoded


# =============================================================================
# Reusable Greenhouse Skill & Program Templates (pure restricted Python!)
# =============================================================================

_SKILL_SCAN_AND_INSPECT_RIPE = """def run(zone_id):
    navigate_to_zone(zone_id, bay_index=2)
    scan = scan_zone(zone_id, min_ripeness=0.80, max_results=24)
    if not scan.get("ok"):
        return scan
    chosen = None
    for t in scan.get("tomatoes", []):
        if not t["observed_defect"] and t["estimated_diameter_mm"] >= 50.0:
            chosen = t
            break
    if chosen is None:
        return {"ok": False, "detail_code": "no_grade_a_found"}
    navigate_to_zone(zone_id, bay_index=chosen["bay_index"])
    insp = inspect_cluster(chosen["cluster_id"], viewpoint="front")
    if not insp.get("ok"):
        return insp
    return {"ok": True, "tomato_id": chosen["tomato_id"], "cluster_id": chosen["cluster_id"], "bay_index": chosen["bay_index"]}
"""

_SKILL_PICK_TOMATO_ADAPTIVE = """def run(zone_id, desired_grade="grade_a", allow_occluded=True):
    def classify(item):
        if item["observed_defect"] or item["estimated_ripeness"] < 0.65:
            return "defect"
        if item["estimated_ripeness"] >= 0.80 and item["estimated_diameter_mm"] >= 50.0:
            return "grade_a"
        return "grade_b"

    for search_bay in (2, 5, 10, 15):
        navigate_to_zone(zone_id, bay_index=search_bay)
        min_r = 0.80 if desired_grade == "grade_a" else (0.65 if desired_grade == "grade_b" else 0.0)
        scan = scan_zone(zone_id, min_ripeness=min_r, max_results=32)
        if not scan.get("ok"):
            continue
        for t in scan.get("tomatoes", []):
            if classify(t) != desired_grade:
                continue
            if not allow_occluded and t["front_occlusion"] > 0.55:
                continue
            navigate_to_zone(zone_id, bay_index=t["bay_index"])
            axis = [1.0, 0.0, 0.0]
            if t["front_occlusion"] > 0.55:
                insp = inspect_cluster(t["cluster_id"], viewpoint="side_left")
                if insp.get("ok"):
                    for member in insp.get("tomatoes", []):
                        if member["tomato_id"] == t["tomato_id"]:
                            axis = member["recommended_approach_axis"]
                            break
            chk = check_reachability(t["tomato_id"], approach_axis=axis)
            if not chk.get("reachable"):
                continue
            picked = pick_tomato(t["tomato_id"], approach_axis=axis, grip_force=0.75)
            if picked.get("ok"):
                return picked
    return {"ok": False, "detail_code": "no_pickable_target_for_grade"}
"""

_SKILL_SORT_HELD_TOMATO = """def run():
    state = get_robot_state()
    holding = state.get("holding")
    if holding is None:
        return {"ok": False, "detail_code": "gripper_empty"}
    if holding["observed_defect"] or holding["estimated_ripeness"] < 0.65:
        target_bin = "bin_defect"
    elif holding["estimated_ripeness"] >= 0.80 and holding["estimated_diameter_mm"] >= 50.0:
        target_bin = "bin_grade_a"
    else:
        target_bin = "bin_grade_b"
    nav = navigate_to_workbench()
    if not nav.get("ok"):
        return nav
    return place_in_bin(target_bin)
"""

_SKILL_HARVEST_AND_SORT_BATCH = """def run(zones, required_grades, target_count):
    plan = [required_grades[i % len(required_grades)] for i in range(target_count)]
    sorted_items = []
    for idx, grade in enumerate(plan):
        zone_id = zones[idx % len(zones)]
        picked = pick_tomato_adaptive(zone_id=zone_id, desired_grade=grade, allow_occluded=True)
        if not picked.get("ok"):
            for alt_zone in zones:
                picked = pick_tomato_adaptive(zone_id=alt_zone, desired_grade=grade, allow_occluded=True)
                if picked.get("ok"):
                    break
        if not picked.get("ok"):
            return {"ok": False, "detail_code": picked.get("detail_code", "batch_pick_failed"), "sorted": sorted_items}
        placed = sort_held_tomato_to_workbench()
        if not placed.get("ok"):
            return {"ok": False, "detail_code": placed.get("detail_code", "batch_place_failed"), "sorted": sorted_items}
        sorted_items.append(placed)
    return {"ok": True, "sorted_count": len(sorted_items), "items": sorted_items}
"""

_PROGRAM_LOCATE_RIPE = (
    _SKILL_SCAN_AND_INSPECT_RIPE
    + "\nctx = get_task_context()\nresult = run(ctx['target_zones'][0])\n"
)

_PROGRAM_PICK_RIPE_STANDALONE = (
    _SKILL_PICK_TOMATO_ADAPTIVE
    + "\nctx = get_task_context()\nresult = run(ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=False)\n"
)

_PROGRAM_PICK_RIPE_WITH_SKILL = """ctx = get_task_context()
z = ctx["target_zones"][0]
found = scan_and_inspect_ripe_cluster(zone_id=z)
if found.get("ok"):
    insp = inspect_cluster(found["cluster_id"], viewpoint="side_left")
    axis = [1.0, 0.0, 0.0]
    for m in insp.get("tomatoes", []):
        if m["tomato_id"] == found["tomato_id"]:
            axis = m["recommended_approach_axis"]
            break
    chk = check_reachability(found["tomato_id"], approach_axis=axis)
    if chk.get("reachable"):
        result = pick_tomato(found["tomato_id"], approach_axis=axis, grip_force=0.75)
    else:
        result = {"ok": False, "detail_code": chk.get("reason", "unreachable")}
else:
    result = found
"""

_PROGRAM_PICK_OCCLUDED = (
    _SKILL_PICK_TOMATO_ADAPTIVE
    + "\nctx = get_task_context()\nresult = run(ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=True)\n"
)

_PROGRAM_HARVEST_SORT_ONE_WITH_SKILL = (
    _SKILL_SORT_HELD_TOMATO.replace("def run():", "def sort_held():")
    + "\nctx = get_task_context()\n"
    + "p = pick_tomato_adaptive(zone_id=ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=True)\n"
    + "result = sort_held() if p.get('ok') else p\n"
)

_PROGRAM_HARVEST_SORT_ONE_STANDALONE = (
    _SKILL_PICK_TOMATO_ADAPTIVE.replace("def run(", "def pick_one(")
    + "\n"
    + _SKILL_SORT_HELD_TOMATO.replace("def run():", "def sort_held():")
    + "\nctx = get_task_context()\n"
    + "p = pick_one(ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=True)\n"
    + "result = sort_held() if p.get('ok') else p\n"
)

_PROGRAM_MULTI_SORT_COMPOSITE = (
    _SKILL_HARVEST_AND_SORT_BATCH
    + "\nctx = get_task_context()\n"
    + "result = run(ctx['target_zones'], ctx['required_grades'], ctx['target_count'])\n"
)

_PROGRAM_MULTI_SORT_STANDALONE = (
    _SKILL_PICK_TOMATO_ADAPTIVE.replace("def run(", "def pick_tomato_adaptive(")
    + "\n"
    + _SKILL_SORT_HELD_TOMATO.replace("def run():", "def sort_held_tomato_to_workbench():")
    + "\n"
    + _SKILL_HARVEST_AND_SORT_BATCH
    + "\nctx = get_task_context()\n"
    + "result = run(ctx['target_zones'], ctx['required_grades'], ctx['target_count'])\n"
)


__all__ = [
    "CandidateIterationOutput",
    "DeterministicBlindVerifier",
    "DeterministicDiagnosticProposer",
    "LlmBlindVerifierStrategy",
    "LlmProposerStrategy",
    "ProposerStrategy",
    "VerifierStrategy",
]
