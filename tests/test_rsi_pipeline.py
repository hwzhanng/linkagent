"""End-to-end tests for the 3-Phase ASPIRE-inspired Greenhouse RSI pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from module.agent import AgentToolSpec, BaseChatModel, MockChatModel, ModelTurn, TopAgent
from module.rsi import (
    BlindVerifierRunner,
    BlockByBlockRunner,
    CampaignConfig,
    CampaignOrchestrator,
    CandidateIterationOutput,
    DeterministicBlindVerifier,
    DeterministicEvoCandidateGenerator,
    EvoSearchEngine,
    LlmBlindVerifierStrategy,
    LlmProposerStrategy,
    SkillCurator,
    SplitEvaluator,
    audit_seed_partitions,
    sanitize_proposal_for_verifier,
    summarize_campaign_costs,
)
from module.sim import (
    IsaacSimBridgeBackend,
    MockGreenhouseBackend,
    PUBLIC_PRIMITIVE_NAMES,
    build_greenhouse_task_suite,
)
from module.skills.library import (
    ExecutableSkillEntry,
    SkillEditProposal,
    SkillLibraryStore,
    SkillReport,
    VerificationVerdict,
)
from module.runtime import AgentRuntime, RuntimeContext
from module.tools.env import MockEnv
from proto import Observation
from proto.greenhouse import GreenhouseTaskSpec
from task.rsi_greenhouse import RsiGreenhouseTask


class _StubJsonChatModel(BaseChatModel):
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)

    def invoke(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[AgentToolSpec],
    ) -> ModelTurn:
        del messages, tools
        return ModelTurn(content=json.dumps(self._payloads.pop(0)), stop_reason="stop")


class _FailingFirstThenSkillReusingProposer:
    """Fails task_0 when skill library is empty, succeeds once skill is promoted (tests Rerun Sweep)."""

    def propose_initial(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        explore_context: Mapping[str, Any] | None = None,
    ) -> CandidateIterationOutput:
        del explore_context
        promoted = {s.skill_id for s in library_store.list_promoted_executables()}
        if task_spec.goal_type == "harvest_and_sort_one":
            if "pick_tomato_adaptive" in promoted:
                code = (
                    "ctx = get_task_context()\n"
                    "p = pick_tomato_adaptive(zone_id=ctx['target_zones'][0], desired_grade='grade_a', allow_occluded=True)\n"
                    "navigate_to_workbench()\n"
                    "result = place_in_bin('bin_grade_a') if p.get('ok') else p\n"
                )
                return CandidateIterationOutput(code, "v00 using promoted pick_tomato_adaptive", ("pick_tomato_adaptive",))
            # Deliberately weak before library has pick_tomato_adaptive
            return CandidateIterationOutput(
                "result = {'ok': False, 'reason': 'missing_pick_skill'}\n",
                "v00 weak without library",
                (),
            )
        # Task 2 learns pick_tomato_adaptive directly
        from module.rsi.strategy import DeterministicDiagnosticProposer

        return DeterministicDiagnosticProposer().propose_initial(
            task_spec=task_spec, library_store=library_store
        )

    def refine_from_failures(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        previous_code: str,
        eval_result: Any,
        iteration: int,
    ) -> CandidateIterationOutput:
        if task_spec.goal_type == "harvest_and_sort_one":
            return CandidateIterationOutput(previous_code, f"v{iteration:02d} still blocked", ())
        from module.rsi.strategy import DeterministicDiagnosticProposer

        return DeterministicDiagnosticProposer().refine_from_failures(
            task_spec=task_spec,
            library_store=library_store,
            previous_code=previous_code,
            eval_result=eval_result,
            iteration=iteration,
        )

    def finalize_skill_report(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        best_code: str,
        dev_result: Any,
        unseen_result: Any,
        consulted_skill_ids: Sequence[str],
    ) -> SkillReport:
        from module.rsi.strategy import DeterministicDiagnosticProposer

        return DeterministicDiagnosticProposer().finalize_skill_report(
            task_spec=task_spec,
            library_store=library_store,
            best_code=best_code,
            dev_result=dev_result,
            unseen_result=unseen_result,
            consulted_skill_ids=consulted_skill_ids,
        )


class RsiEndToEndTests(unittest.TestCase):
    def test_full_six_task_greenhouse_rsi_campaign_and_dynamic_agent_tools(self) -> None:
        suite = build_greenhouse_task_suite()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib_dir = root / "skill_library"
            run_root = root / "campaign_run"
            store = SkillLibraryStore(lib_dir, allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
            self.assertEqual((), store.list_promoted_executables())

            # Before RSI: RsiGreenhouseTask only exposes the 12 fixed primitives
            task_before = RsiGreenhouseTask(
                task_id="gh_05_multi_grade_sorting",
                skill_library_dir=str(lib_dir),
                seed=77,
            )
            try:
                env = MockEnv(observations=[Observation(sequence=0)])
                ctx = RuntimeContext(env)
                tools_before = {t.name for t in task_before.build_tools(ctx)}
                self.assertEqual(set(PUBLIC_PRIMITIVE_NAMES), tools_before)
            finally:
                task_before.close()

            # Run full 6-task RSI campaign!
            cfg = CampaignConfig(
                dev_seeds=(51, 52, 53, 54),
                unseen_seeds=(66, 67, 68),
                heldout_seeds=(1, 2, 3, 4, 5),
                verify_seed_count=3,
                max_debug_rounds=3,
            )
            orch = CampaignOrchestrator(
                run_root=run_root,
                library_store=store,
                backend_factory=MockGreenhouseBackend,
                config=cfg,
            )
            report = orch.run_campaign(suite)

            # Verify seeding audit, sealing, curriculum log, progress report
            self.assertTrue(report.seeding_audit.passed)
            self.assertTrue((run_root / "environment.json").is_file())
            self.assertTrue((run_root / "curriculum.md").is_file())
            self.assertTrue((run_root / "progress.md").is_file())
            self.assertTrue((run_root / "campaign_report.json").is_file())
            self.assertNotEqual(report.initial_library_hash, report.final_library_hash)

            # Verify skills were discovered, blind-verified, linted, and promoted (including DAG composite!)
            promoted_execs = set(report.promoted_executable_skills)
            self.assertTrue(
                {
                    "scan_and_inspect_ripe_cluster",
                    "pick_tomato_adaptive",
                    "sort_held_tomato_to_workbench",
                    "harvest_and_sort_batch",
                }.issubset(promoted_execs),
                promoted_execs,
            )
            self.assertGreaterEqual(len(report.promoted_playbook_entries), 3)

            # Verify held-out generalization across all 6 greenhouse tasks!
            self.assertGreaterEqual(report.mean_best_heldout_rate, 0.90)
            for rec in report.task_records:
                self.assertEqual("done", rec.status)
                self.assertGreaterEqual(rec.best_heldout_rate, 0.80, rec.task_id)

            # Verify cross-task transfer grading recorded USEFUL evidence on reused skills
            pick_skill = store.get_executable("pick_tomato_adaptive")
            assert pick_skill is not None
            self.assertGreaterEqual(pick_skill.grade_counts["useful"], 1)

            # Verify entire promoted skill library passes static SkillLinter with 0 errors
            lint_results = store.lint_all()
            self.assertTrue(lint_results)
            for name, rep in lint_results.items():
                self.assertTrue(rep.passed, f"{name}: {rep.as_dict()}")

            # After RSI: RsiGreenhouseTask DYNAMICALLY exposes all 4 promoted skills as AgentTools
            # AND TopAgent + AgentRuntime completes gh_05 in 1 composite skill call!
            task_after = RsiGreenhouseTask(
                task_id="gh_05_multi_grade_sorting",
                skill_library_dir=str(lib_dir),
                seed=99,
            )
            mock_env = MockEnv(observations=[Observation(sequence=0)])
            ctx = RuntimeContext(mock_env)
            tools_after = task_after.build_tools(ctx)
            tool_names_after = {t.name for t in tools_after}
            self.assertIn("harvest_and_sort_batch", tool_names_after)
            self.assertIn("pick_tomato_adaptive", tool_names_after)
            self.assertIn("sort_held_tomato_to_workbench", tool_names_after)

            model = MockChatModel(
                tool_sequence=[
                    {
                        "name": "harvest_and_sort_batch",
                        "arguments": {
                            "zones": ["zone_c"],
                            "required_grades": ["grade_a", "grade_b", "defect"],
                            "target_count": 3,
                        },
                    }
                ],
                final_output="Harvested and sorted 3 mixed-grade tomatoes.",
            )
            agent = TopAgent(
                model=model,
                tools=tools_after,
                system_prompt=task_after.build_prompt(),
            )
            runtime = AgentRuntime(
                context=ctx,
                task=task_after,
                agent=agent,
                max_steps=2,
            )
            rt_report = runtime.run()
            self.assertTrue(rt_report.completed)
            self.assertEqual(1, rt_report.control_steps)

    def test_blind_verifier_refutes_broken_proposal_and_sanitizes_leaks(self) -> None:
        suite = {t.task_id: t for t in build_greenhouse_task_suite()}
        task = suite["gh_02_pick_single_ripe"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillLibraryStore(root / "lib", allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
            bad_skill = ExecutableSkillEntry(
                skill_id="broken_pick",
                version=1,
                description="Broken picker referencing seeds 51, 52 and findings.md.",
                trigger="Always",
                code="def run(zone_id):\n    navigate_to_zone(zone_id, bay_index=0)\n    return {'ok': False}\n",
                parameters_schema={
                    "type": "object",
                    "properties": {"zone_id": {"type": "string"}},
                    "required": ["zone_id"],
                    "additionalProperties": False,
                },
                evidence=("fixed on seeds 51, 52 see fix_code.py",),
            )
            report = SkillReport(
                task_id=task.task_id,
                library_hash=store.library_hash,
                proposed_executable_skills=(bad_skill,),
            )

            # Sanitizer must scrub concrete seed numbers and proposer file paths
            sanitized, _ = sanitize_proposal_for_verifier(report)
            self.assertNotIn("51", sanitized)
            self.assertNotIn("findings.md", sanitized)
            self.assertNotIn("fix_code.py", sanitized)

            evaluator = SplitEvaluator(backend_factory=MockGreenhouseBackend)
            verifier = BlindVerifierRunner(
                evaluator=evaluator,
                strategy=DeterministicBlindVerifier(),
                max_attempts=2,
            )
            ver_report = verifier.verify_proposals(
                task_spec=task,
                skill_report=report,
                library_store=store,
                verify_dir=root / "verify",
                verify_seeds=(51, 52, 53),
            )
            self.assertEqual(VerificationVerdict.REFUTED, ver_report.verdict)
            self.assertTrue(ver_report.gaps)

            # Curator refuses to promote REFUTED proposal
            curator = SkillCurator(store)
            summary = curator.curate_after_verification(
                report=report,
                verification=ver_report,
            )
            self.assertEqual((), summary.promoted_executable_ids)
            self.assertEqual((), store.list_promoted_executables())

            # Anti-cheat quarantine check on privileged access attempt
            cheat_eval = evaluator.evaluate_program(
                task_spec=task,
                program_source="ctx = get_task_context()\nresult = ctx['ground_truth']\n",
                seeds=(51,),
                partition="dev",
                output_root=root / "cheat",
                library_store=store,
            )
            self.assertFalse(cheat_eval.non_privileged_audit_ok)
            self.assertEqual(0, cheat_eval.pass_count)

    def test_phase3_rerun_sweep_lifts_early_failing_task_after_library_grows(self) -> None:
        suite = {t.task_id: t for t in build_greenhouse_task_suite()}
        # Put harvest_and_sort_one with NO prereqs so it runs BEFORE pick_single_ripe,
        # fails under empty library, then gets rescued by Phase-3 Rerun Sweep!
        t_early = GreenhouseTaskSpec(
            task_id="gh_04_harvest_and_sort_single",
            family="sorting",
            description="Harvest and sort one Grade-A tomato.",
            goal_type="harvest_and_sort_one",
            target_zones=("zone_a",),
            target_count=1,
            required_grades=("grade_a",),
            max_steps=110,
            required_capabilities=("workbench_sorting",),
            prerequisites=(),
        )
        t_teacher = GreenhouseTaskSpec(
            task_id="gh_02_pick_single_ripe",
            family="harvest",
            description="Pick one Grade-A tomato.",
            goal_type="pick_ripe",
            target_zones=("zone_a",),
            target_count=1,
            required_grades=("grade_a",),
            max_steps=80,
            required_capabilities=("safe_ripe_pick",),
            prerequisites=(),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillLibraryStore(root / "lib", allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
            cfg = CampaignConfig(
                dev_seeds=(51, 52, 53),
                unseen_seeds=(66, 67),
                heldout_seeds=(1, 2, 3),
                verify_seed_count=3,
                max_debug_rounds=2,
                enable_rerun_sweep=True,
                enable_evosearch=False,
            )
            orch = CampaignOrchestrator(
                run_root=root / "run",
                library_store=store,
                backend_factory=MockGreenhouseBackend,
                config=cfg,
                proposer_strategy=_FailingFirstThenSkillReusingProposer(),
            )
            # Pick order is alphabetical when score ties; give t_early task_id sorting first via tasks
            report = orch.run_campaign((t_early, t_teacher))
            by_id = {r.task_id: r for r in report.task_records}
            # Because gh_02 sorts alphabetically before gh_04 when both have score 10, let's verify
            # if gh_04 ran after gh_02 it already passed OR if gh_04 ran first it was rerun!
            self.assertGreaterEqual(by_id["gh_04_harvest_and_sort_single"].best_heldout_rate, 0.99)
            self.assertIn("pick_tomato_adaptive", report.promoted_executable_skills)

            # Force explicit rerun sweep case: name early task "aa_sort_first" so it runs FIRST!
            store2 = SkillLibraryStore(root / "lib2", allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
            t_first = GreenhouseTaskSpec(
                task_id="aa_sort_first",
                family="sorting",
                description="Harvest and sort one Grade-A tomato.",
                goal_type="harvest_and_sort_one",
                target_zones=("zone_a",),
                target_count=1,
                required_grades=("grade_a",),
                max_steps=110,
                required_capabilities=("workbench_sorting",),
                prerequisites=(),
            )
            orch2 = CampaignOrchestrator(
                run_root=root / "run2",
                library_store=store2,
                backend_factory=MockGreenhouseBackend,
                config=cfg,
                proposer_strategy=_FailingFirstThenSkillReusingProposer(),
            )
            rep2 = orch2.run_campaign((t_first, t_teacher))
            r_first = next(r for r in rep2.task_records if r.task_id == "aa_sort_first")
            self.assertEqual(0.0, r_first.heldout_pass_rate)
            self.assertIn("aa_sort_first", rep2.rerun_task_ids)
            self.assertEqual(1.0, r_first.rerun_heldout_pass_rate)
            self.assertFalse(r_first.harmful_library_regression)
            self.assertTrue((root / "run2" / "tasks" / "aa_sort_first" / "rerun_02" / "fix_code.py").is_file())

    def test_phase3_evosearch_solves_hard_task_and_detects_plateau(self) -> None:
        suite = {t.task_id: t for t in build_greenhouse_task_suite()}
        task = suite["gh_03_pick_occluded_tomato"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillLibraryStore(root / "lib", allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
            evaluator = SplitEvaluator(backend_factory=MockGreenhouseBackend)
            evo = EvoSearchEngine(
                evaluator=evaluator,
                generator=DeterministicEvoCandidateGenerator(),
                k_candidates=4,
                max_iterations=3,
                target_rate=0.85,
            )
            res = evo.run(
                task_spec=task,
                seed_code="result = {'ok': False}\n",
                library_store=store,
                dev_seeds=(51, 52, 53),
                output_dir=root / "evo_ok",
            )
            self.assertEqual("solved", res.stop_reason)
            self.assertEqual(1.0, res.best_dev_result.pass_rate)
            self.assertTrue(res.best_code_path.is_file())

            # Plateau detection when generator produces no improving candidates
            class _StagnantGen:
                def generate_candidates(self, **kwargs: Any) -> list[tuple[str, str]]:
                    seed_code = kwargs["seed_candidate_code"]
                    return [("candidate_A", seed_code), ("candidate_B", "result = {'ok': False}\n")]

            evo_stuck = EvoSearchEngine(
                evaluator=evaluator,
                generator=_StagnantGen(),
                k_candidates=2,
                max_iterations=5,
                target_rate=0.85,
                plateau_patience=2,
            )
            res_stuck = evo_stuck.run(
                task_spec=task,
                seed_code="result = {'ok': False}\n",
                library_store=store,
                dev_seeds=(51, 52),
                output_dir=root / "evo_plateau",
            )
            self.assertEqual("plateau", res_stuck.stop_reason)
            self.assertEqual(3, res_stuck.iterations_completed)

    def test_seeding_audit_rejects_overlap_and_llm_strategies_and_cli_work(self) -> None:
        suite = build_greenhouse_task_suite()
        bad_audit = audit_seed_partitions(
            dev_seeds=(51, 52),
            unseen_seeds=(52, 66),
            heldout_seeds=(1, 2),
            backend_factory=MockGreenhouseBackend,
            task_spec=suite[0],
        )
        self.assertFalse(bad_audit.passed)
        self.assertFalse(bad_audit.disjoint_ok)

        # LLM-backed Proposer & Blind Verifier JSON round-trip
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillLibraryStore(root / "lib", allowed_primitives=PUBLIC_PRIMITIVE_NAMES)
            good_code = (
                "ctx = get_task_context()\n"
                "z = ctx['target_zones'][0]\n"
                "navigate_to_zone(z, bay_index=2)\n"
                "scan = scan_zone(z, min_ripeness=0.80, max_results=24)\n"
                "t = next(x for x in scan['tomatoes'] if not x['observed_defect'] and x['estimated_diameter_mm'] >= 50.0)\n"
                "navigate_to_zone(z, bay_index=t['bay_index'])\n"
                "result = inspect_cluster(t['cluster_id'], viewpoint='front')\n"
            )
            proposer_model = _StubJsonChatModel(
                [
                    {"program_code": good_code, "changelog_note": "v00 llm", "consulted_skill_ids": []},
                    {"grades": [], "proposed_executable_skills": [], "proposed_playbook_entries": []},
                ]
            )
            verifier_model = _StubJsonChatModel([{"program_code": good_code}])
            cfg = CampaignConfig(
                dev_seeds=(51, 52),
                unseen_seeds=(66,),
                heldout_seeds=(1, 2),
                verify_seed_count=2,
                max_debug_rounds=1,
                enable_rerun_sweep=False,
                enable_evosearch=False,
            )
            orch = CampaignOrchestrator(
                run_root=root / "llm_run",
                library_store=store,
                backend_factory=MockGreenhouseBackend,
                config=cfg,
                proposer_strategy=LlmProposerStrategy(
                    proposer_model, allowed_primitives=sorted(PUBLIC_PRIMITIVE_NAMES)
                ),
                verifier_strategy=LlmBlindVerifierStrategy(
                    verifier_model, allowed_primitives=sorted(PUBLIC_PRIMITIVE_NAMES)
                ),
            )
            rep = orch.run_campaign((suite[0],))
            self.assertEqual(1.0, rep.mean_best_heldout_rate)

            # CLI smoke test: campaign -> lint -> inspect
            cli_lib = root / "cli_lib"
            cli_run = root / "cli_run"
            for cmd in (
                [
                    sys.executable,
                    "-m",
                    "script.run_rsi",
                    "campaign",
                    "--run-root",
                    str(cli_run),
                    "--library-dir",
                    str(cli_lib),
                    "--tasks",
                    "gh_01_locate_ripe_cluster,gh_02_pick_single_ripe",
                ],
                [
                    sys.executable,
                    "-m",
                    "script.run_rsi",
                    "campaign",
                    "--run-root",
                    str(cli_run),
                    "--library-dir",
                    str(cli_lib),
                    "--tasks",
                    "gh_01_locate_ripe_cluster,gh_02_pick_single_ripe",
                    "--resume",
                ],
                [
                    sys.executable,
                    "-m",
                    "script.run_rsi",
                    "lint",
                    "--library-dir",
                    str(cli_lib),
                ],
                [
                    sys.executable,
                    "-m",
                    "script.run_rsi",
                    "inspect",
                    "--library-dir",
                    str(cli_lib),
                ],
                [
                    sys.executable,
                    "-m",
                    "script.run_rsi",
                    "stats",
                    "--run-root",
                    str(cli_run),
                ],
                [
                    sys.executable,
                    "-m",
                    "script.run_rsi",
                    "grow",
                    "--eval-root",
                    str(root / "cli_grow"),
                    "--library-dir",
                    str(cli_lib),
                    "--task-id",
                    "gh_04_harvest_and_sort_single",
                    "--seeds",
                    "1,2",
                ],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
                parsed = json.loads(proc.stdout)
                self.assertIsInstance(parsed, dict)

    def test_llm_self_repair_proposed_edits_resume_block_growth_and_telemetry(self) -> None:
        suite = {t.task_id: t for t in build_greenhouse_task_suite()}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillLibraryStore(root / "lib", allowed_primitives=PUBLIC_PRIMITIVE_NAMES)

            # 1. LLM JSON + AST self-repair loop: broken JSON -> forbidden import -> repaired code
            class _RepairModel(BaseChatModel):
                def __init__(self) -> None:
                    self.calls = 0

                def invoke(self, messages, tools):
                    del messages, tools
                    self.calls += 1
                    if self.calls == 1:
                        return ModelTurn(content="not valid json at all", stop_reason="stop")
                    if self.calls == 2:
                        return ModelTurn(
                            content=json.dumps({"program_code": "import os\nresult = {'bad': 1}"}),
                            stop_reason="stop",
                        )
                    return ModelTurn(
                        content=json.dumps(
                            {
                                "program_code": "ctx = get_task_context()\nresult = {'ok': True}\n",
                                "changelog_note": "repaired cleanly",
                            }
                        ),
                        stop_reason="stop",
                    )

            rmodel = _RepairModel()
            llm_prop = LlmProposerStrategy(
                rmodel,
                allowed_primitives=sorted(PUBLIC_PRIMITIVE_NAMES),
                max_format_retries=2,
            )
            cand = llm_prop.propose_initial(
                task_spec=suite["gh_01_locate_ripe_cluster"],
                library_store=store,
                explore_context={"zones": ["zone_a"]},
            )
            self.assertEqual(3, rmodel.calls)
            self.assertIn("get_task_context()", cand.program_code)

            # 2. Campaign crash-resume + Stage-0 task_analysis.md + frozen library + cost telemetry
            cfg = CampaignConfig(
                dev_seeds=(51, 52, 53),
                unseen_seeds=(66, 67),
                heldout_seeds=(1, 2, 3),
                verify_seed_count=3,
                max_debug_rounds=3,
            )
            run_root = root / "resume_run"
            orch1 = CampaignOrchestrator(
                run_root=run_root,
                library_store=store,
                backend_factory=MockGreenhouseBackend,
                config=cfg,
            )
            r1 = orch1.run_campaign(
                (suite["gh_01_locate_ripe_cluster"], suite["gh_02_pick_single_ripe"])
            )
            self.assertTrue((run_root / "campaign_state.json").is_file())
            self.assertTrue(
                (run_root / "tasks" / "gh_01_locate_ripe_cluster" / "task_analysis.md").is_file()
            )
            self.assertTrue(
                (
                    run_root
                    / "tasks"
                    / "gh_01_locate_ripe_cluster"
                    / "validation"
                    / "frozen_library"
                    / "frozen-manifest.sha256"
                ).is_file()
            )
            self.assertEqual(2, len(r1.task_records))

            # Resume with additional tasks; gh_01 and gh_02 remain done & are not rerun
            orch2 = CampaignOrchestrator(
                run_root=run_root,
                library_store=store,
                backend_factory=MockGreenhouseBackend,
                config=cfg,
            )
            r2 = orch2.run_campaign(
                (
                    suite["gh_01_locate_ripe_cluster"],
                    suite["gh_02_pick_single_ripe"],
                    suite["gh_04_harvest_and_sort_single"],
                    suite["gh_05_multi_grade_sorting"],
                ),
                resume=True,
            )
            self.assertEqual(4, len(r2.task_records))
            self.assertGreaterEqual(r2.mean_best_heldout_rate, 0.90)

            # Telemetry summary
            stats = summarize_campaign_costs(run_root)
            self.assertGreater(stats.total_episodes, 20)
            self.assertGreater(stats.total_sim_steps, 100)
            self.assertIn("heldout", stats.by_partition)
            self.assertIn("scan_zone", stats.by_primitive)

            # 3. Proposed edit to existing promoted skill goes through Blind Verifier -> v2 + changelog
            existing = store.get_executable("scan_and_inspect_ripe_cluster")
            assert existing is not None
            edit_report = SkillReport(
                task_id="gh_01_locate_ripe_cluster",
                library_hash=store.library_hash,
                proposed_edits=(
                    SkillEditProposal(
                        target_kind="executable",
                        target_id="scan_and_inspect_ripe_cluster",
                        reason="Clarify trigger and preserve Grade-A check",
                        updated_trigger="Scanning large greenhouse zones for Grade-A ripe clusters.",
                        updated_code_or_snippet=existing.code,
                    ),
                ),
            )
            evaluator = SplitEvaluator(backend_factory=MockGreenhouseBackend)
            verifier = BlindVerifierRunner(
                evaluator=evaluator,
                strategy=DeterministicBlindVerifier(),
            )
            ver = verifier.verify_proposals(
                task_spec=suite["gh_01_locate_ripe_cluster"],
                skill_report=edit_report,
                library_store=store,
                verify_dir=root / "verify_edit",
                verify_seeds=(51, 52, 53),
            )
            self.assertEqual(VerificationVerdict.VERIFIED, ver.verdict)
            curation = SkillCurator(store).curate_after_verification(
                report=edit_report, verification=ver
            )
            self.assertEqual(("executable:scan_and_inspect_ripe_cluster",), curation.applied_edit_ids)
            updated_skill = store.get_executable("scan_and_inspect_ripe_cluster")
            assert updated_skill is not None
            self.assertEqual(2, updated_skill.version)

            # 4. ASPIRE BEHAVIOR block-by-block growth: 3 blocks on empty library vs 1 block on promoted library!
            empty_store = SkillLibraryStore(
                root / "empty_lib", allowed_primitives=PUBLIC_PRIMITIVE_NAMES
            )
            runner = BlockByBlockRunner(backend_factory=MockGreenhouseBackend, max_blocks=5)
            cold_eval = runner.evaluate_frozen_library_agentic(
                task_spec=suite["gh_05_multi_grade_sorting"],
                seeds=(1, 2),
                library_store=empty_store,
                eval_root=root / "block_cold",
            )
            warm_eval = runner.evaluate_frozen_library_agentic(
                task_spec=suite["gh_05_multi_grade_sorting"],
                seeds=(1, 2),
                library_store=store,
                eval_root=root / "block_warm",
            )
            self.assertEqual(1.0, cold_eval["pass_rate"])
            self.assertEqual(3.0, cold_eval["mean_blocks_used"])
            self.assertEqual(1.0, warm_eval["pass_rate"])
            self.assertEqual(1.0, warm_eval["mean_blocks_used"])

            # 5. Evaluator cleanly handles IsaacBridgeTimeoutError without crashing batch
            timeout_eval = SplitEvaluator(
                backend_factory=lambda: IsaacSimBridgeBackend(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    fresh_process_per_episode=True,
                    request_timeout_s=0.2,
                )
            )
            t_res = timeout_eval.evaluate_program(
                task_spec=suite["gh_01_locate_ripe_cluster"],
                program_source="result = {'ok': True}\n",
                seeds=(51,),
                partition="dev",
                output_root=root / "timeout_eval",
                library_store=store,
                record_keyframes=False,
            )
            self.assertEqual(0, t_res.pass_count)
            self.assertEqual("sim_worker_timeout", t_res.outcomes[0].detail_code)


if __name__ == "__main__":
    unittest.main()
