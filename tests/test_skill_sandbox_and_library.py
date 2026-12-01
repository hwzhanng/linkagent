"""Unit tests for AST skill sandbox, static linter, and hybrid skill library store."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from module.skills.core import AtomicSkillStatus, ManualClock
from module.skills.library import (
    ExecutableSkillEntry,
    MisfitKind,
    PlaybookEntry,
    SkillGrade,
    SkillGradeRecord,
    SkillLibraryStore,
    SkillLifecycleState,
    SkillLinter,
    SkillPromotionError,
    SkillProvenance,
    VerificationReport,
    VerificationVerdict,
)
from module.skills.sandbox import (
    SkillCodeSandbox,
    SkillExecutionRequest,
)


def _verified_report(task_id: str = "gh_01") -> VerificationReport:
    return VerificationReport(
        report_id=f"ver-{task_id}",
        task_id=task_id,
        proposal_digest="abc123",
        verdict=VerificationVerdict.VERIFIED,
        attempts_used=1,
        passed_seeds=5,
        total_seeds=5,
        reading_rules_ok=True,
    )


class SkillSandboxAndLibraryTests(unittest.TestCase):
    def test_sandbox_blocks_imports_dunders_and_privileged_access(self) -> None:
        sandbox = SkillCodeSandbox(clock=ManualClock())
        primitives = {"get_state": lambda: {"x": 1}}

        for bad_source, expected_code in (
            ("import os\nresult = os.getcwd()", "forbidden_import"),
            ("result = ().__class__.__bases__", "dunder_or_private_attr"),
            ("s = get_state()\nresult = s['ground_truth']", "privileged_key_access"),
            ("result = eval('1+1')", "forbidden_builtin"),
        ):
            res = sandbox.execute_program(bad_source, primitives=primitives)
            self.assertFalse(res.ok, bad_source)
            self.assertEqual(expected_code, res.detail_code)

    def test_sandbox_enforces_call_budget_and_allows_math(self) -> None:
        sandbox = SkillCodeSandbox(clock=ManualClock(), max_calls=3)
        primitives = {"ping": lambda v: {"v": v}}
        ok_res = sandbox.execute_program(
            "import math\nresult = {'v': ping(round(math.sqrt(9)))['v']}",
            primitives=primitives,
        )
        self.assertTrue(ok_res.ok)
        self.assertEqual({"v": 3}, ok_res.output)

        over_res = sandbox.execute_program(
            "for i in range(5):\n    ping(i)\nresult = {'done': True}",
            primitives=primitives,
        )
        self.assertFalse(over_res.ok)
        self.assertEqual("sandbox_budget_exceeded", over_res.detail_code)

    def test_linter_catches_undefined_helpers_seeded_search_and_schema_mismatch(self) -> None:
        linter = SkillLinter(allowed_primitives=("scan_zone", "pick"))

        # Undefined helper
        bad_undef = ExecutableSkillEntry(
            skill_id="find_ripe",
            version=1,
            description="Find ripe tomato.",
            trigger="When scanning zone",
            code="def run(zone_id):\n    return missing_helper(scan_zone(zone_id))",
            parameters_schema={
                "type": "object",
                "properties": {"zone_id": {"type": "string"}},
                "required": ["zone_id"],
                "additionalProperties": False,
            },
        )
        rep = linter.lint_executable_skill(bad_undef)
        self.assertFalse(rep.passed)
        self.assertTrue(any(e.code == "undefined_name" for e in rep.errors))

        # Seeded search bug without empty guard
        bad_search = ExecutableSkillEntry(
            skill_id="select_pose",
            version=1,
            description="Select best pose.",
            trigger="When choosing approach",
            code=(
                "def run(items):\n"
                "    best_pose = [0.0, 0.0, 1.0]\n"
                "    for item in items:\n"
                "        if item > 0.5:\n"
                "            best_pose = [item, 0.0, 1.0]\n"
                "    return {'pose': best_pose}\n"
            ),
            parameters_schema={
                "type": "object",
                "properties": {"items": {"type": "array"}},
                "required": ["items"],
                "additionalProperties": False,
            },
        )
        rep2 = linter.lint_executable_skill(bad_search)
        self.assertFalse(rep2.passed)
        self.assertTrue(any(e.code == "seeded_search_no_empty_case" for e in rep2.errors))

        # Parameters schema mismatch
        bad_schema = ExecutableSkillEntry(
            skill_id="mismatch_skill",
            version=1,
            description="Schema mismatch.",
            trigger="test",
            code="def run(zone_id):\n    return scan_zone(zone_id)",
            parameters_schema={
                "type": "object",
                "properties": {"wrong_arg": {"type": "string"}},
                "required": ["wrong_arg"],
                "additionalProperties": False,
            },
        )
        rep3 = linter.lint_executable_skill(bad_schema)
        self.assertFalse(rep3.passed)
        self.assertTrue(any(e.code == "schema_signature_mismatch" for e in rep3.errors))

    def test_store_promotion_gates_dag_composition_and_grade_curation(self) -> None:
        with TemporaryDirectory() as tmp:
            store = SkillLibraryStore(
                Path(tmp),
                allowed_primitives=("scan_zone", "pick_tomato"),
            )
            initial_hash = store.library_hash

            # Reject refuted verification
            refuted = VerificationReport(
                report_id="ver-bad",
                task_id="gh_01",
                proposal_digest="xyz",
                verdict=VerificationVerdict.REFUTED,
                attempts_used=2,
                passed_seeds=1,
                total_seeds=5,
                reading_rules_ok=True,
                gaps=("missing reachability check",),
            )
            skill_a = ExecutableSkillEntry(
                skill_id="find_ripest",
                version=1,
                description="Find the ripest tomato in a zone.",
                trigger="Need ripe tomato target",
                code=(
                    "def run(zone_id):\n"
                    "    items = scan_zone(zone_id)\n"
                    "    if not items:\n"
                    "        return {'ok': False, 'detail_code': 'no_tomato'}\n"
                    "    best = sorted(items, key=lambda t: t['ripeness'], reverse=True)[0]\n"
                    "    return {'ok': True, 'tomato_id': best['id']}\n"
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {"zone_id": {"type": "string"}},
                    "required": ["zone_id"],
                    "additionalProperties": False,
                },
                evidence=("gh_01: 5/5 dev",),
                provenance=SkillProvenance(source_task_id="gh_01", dev_pass_rate=1.0),
            )
            with self.assertRaises(SkillPromotionError):
                store.promote_executable_skill(skill_a, verification=refuted)

            # Promote verified skill_a
            promoted_a, lint_a = store.promote_executable_skill(
                skill_a, verification=_verified_report("gh_01")
            )
            self.assertTrue(lint_a.passed)
            self.assertEqual(SkillLifecycleState.PROMOTED, promoted_a.state)
            self.assertNotEqual(initial_hash, store.library_hash)

            # Promote composite skill_b depending on skill_a
            skill_b = ExecutableSkillEntry(
                skill_id="find_and_pick_ripest",
                version=1,
                description="Find ripest tomato and pick it.",
                trigger="Harvest one ripe tomato",
                depends_on_skills=("find_ripest",),
                code=(
                    "def run(zone_id):\n"
                    "    found = find_ripest(zone_id=zone_id)\n"
                    "    if not found['ok']:\n"
                    "        return found\n"
                    "    return pick_tomato(found['tomato_id'])\n"
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {"zone_id": {"type": "string"}},
                    "required": ["zone_id"],
                    "additionalProperties": False,
                },
            )
            promoted_b, lint_b = store.promote_executable_skill(
                skill_b, verification=_verified_report("gh_02")
            )
            self.assertTrue(lint_b.passed)
            self.assertEqual(SkillLifecycleState.PROMOTED, promoted_b.state)

            # Execute composite skill through SandboxedCompositeSkill
            clock = ManualClock()
            sandbox = SkillCodeSandbox(clock=clock)
            primitives = {
                "scan_zone": lambda z: [{"id": "t1", "ripeness": 0.4}, {"id": "t2", "ripeness": 0.95}],
                "pick_tomato": lambda tid: {"ok": True, "picked": tid},
            }
            atomic_skills, _ = store.build_runtime_skill_callables(
                sandbox=sandbox, primitives=primitives, clock=clock
            )
            res = atomic_skills["find_and_pick_ripest"].run(
                SkillExecutionRequest(execution_id="exec-1", params={"zone_id": "zone_a"})
            )
            self.assertEqual(AtomicSkillStatus.SUCCEEDED, res.status)
            self.assertEqual("t2", res.output["picked"])

            # Playbook promotion + LOUD/SILENT misleading repair + WRONG deprecation
            pb = PlaybookEntry(
                entry_id="check_occluded_views",
                topic="perception",
                title="Inspect side viewpoints when occluded",
                trigger="Occlusion ratio exceeds 0.5",
                snippet="items = scan_zone('zone_a')",
                why_it_works="Side view reduces leaf occlusion.",
                evidence=("gh_03: 15/15 dev",),
            )
            store.promote_playbook_entry(pb, verification=_verified_report("gh_03"))
            self.assertTrue((Path(tmp) / "playbook" / "perception.md").is_file())

            # Loud misfit adds precondition, keeps trigger
            action = store.apply_grade(
                SkillGradeRecord(
                    target_kind="playbook",
                    target_id="check_occluded_views",
                    grade=SkillGrade.MISLEADING,
                    task_id="gh_04",
                    note="failed when empty zone",
                    misfit_kind=MisfitKind.LOUD,
                    suggested_precondition="len(scan_zone('zone_a')) > 0",
                )
            )
            self.assertEqual("repaired_misleading", action)
            repaired = store.get_playbook("check_occluded_views")
            assert repaired is not None
            self.assertEqual("len(scan_zone('zone_a')) > 0", repaired.precondition_code)
            self.assertTrue((Path(tmp) / "changelogs" / "check_occluded_views-changelog.md").is_file())

            # WRONG grade immediately deprecates skill_b
            dep_action = store.apply_grade(
                SkillGradeRecord(
                    target_kind="executable",
                    target_id="find_and_pick_ripest",
                    grade=SkillGrade.WRONG,
                    task_id="gh_05",
                    note="bruises soft fruit",
                )
            )
            self.assertEqual("deprecated_wrong", dep_action)
            self.assertEqual(
                ["find_ripest"],
                [s.skill_id for s in store.list_promoted_executables()],
            )


if __name__ == "__main__":
    unittest.main()
