"""Unit tests for the domain-neutral atomic skill core contracts and base."""

from __future__ import annotations

from dataclasses import dataclass
import unittest

from module.skills.core import (
    AtomicSkill,
    AtomicSkillBase,
    AtomicSkillDescriptor,
    AtomicSkillFailureCode,
    AtomicSkillResult,
    AtomicSkillStatus,
    ManualClock,
    SkillTraceEventKind,
)


@dataclass(frozen=True)
class _DummyRequest:
    execution_id: str
    payload: bytes = b""
    should_fail: bool = False


class _DummySkill(AtomicSkillBase):
    descriptor = AtomicSkillDescriptor(
        skill_id="dummy_skill",
        version="1.0.0",
        description="Deterministic dummy skill for core contract verification.",
        effectful=False,
        required_resources=("sim",),
        hardware_approved=False,
    )

    def __init__(self, *, clock: ManualClock) -> None:
        super().__init__(clock=clock)
        self.run_count = 0

    def run(self, request: object) -> AtomicSkillResult:
        execution_id = self._execution_id(request)
        cached = self._cached(execution_id)
        if cached is not None:
            return cached
        assert isinstance(request, _DummyRequest)
        recorder = self._recorder(execution_id)
        self.run_count += 1
        recorder.record(
            "start",
            SkillTraceEventKind.STARTED,
            input_summary={"payload": request.payload},
        )
        self._clock.advance_s(0.25)
        if request.should_fail:
            recorder.record("verify", SkillTraceEventKind.FAILED, message="failed")
            return self._result(
                recorder,
                status=AtomicSkillStatus.RETRYABLE_FAILURE,
                failure_code=AtomicSkillFailureCode.VERIFICATION_FAILED,
                detail_code="grasp_slip_detected",
                message="dummy verification failed",
            )
        recorder.record("finish", SkillTraceEventKind.SUCCEEDED, output_summary={"ok": True})
        return self._result(
            recorder,
            status=AtomicSkillStatus.SUCCEEDED,
            message="ok",
            output={"value": 42},
        )


class SkillCoreTests(unittest.TestCase):
    def test_idempotency_binary_summarization_and_duration(self) -> None:
        clock = ManualClock(start_ns=10_000_000_000)
        skill = _DummySkill(clock=clock)
        self.assertIsInstance(skill, AtomicSkill)

        req = _DummyRequest(execution_id="exec-1", payload=b"\x01\x02\x03\x04")
        first = skill.run(req)
        second = skill.run(req)

        self.assertEqual(first, second)
        self.assertEqual(1, skill.run_count)
        self.assertTrue(first.success)
        self.assertIsNone(first.failure_code)
        self.assertIsNone(first.detail_code)
        self.assertAlmostEqual(0.25, first.duration_s)
        self.assertEqual(
            {"type": "binary", "size": 4},
            dict(first.trace[0].input_summary["payload"]),
        )

    def test_failure_supports_generic_category_and_domain_detail_code(self) -> None:
        skill = _DummySkill(clock=ManualClock())
        result = skill.run(_DummyRequest(execution_id="exec-fail", should_fail=True))

        self.assertFalse(result.success)
        self.assertEqual(AtomicSkillFailureCode.VERIFICATION_FAILED, result.failure_code)
        self.assertEqual("grasp_slip_detected", result.detail_code)
        self.assertEqual("grasp_slip_detected", result.as_dict()["detail_code"])

    def test_result_rejects_inconsistent_success_and_detail_code(self) -> None:
        with self.assertRaises(ValueError):
            AtomicSkillResult(
                execution_id="exec-bad",
                skill_id="dummy_skill",
                status=AtomicSkillStatus.SUCCEEDED,
                success=True,
                duration_s=0.0,
                detail_code="unexpected_detail",
            )
        with self.assertRaises(ValueError):
            AtomicSkillResult(
                execution_id="exec-missing-code",
                skill_id="dummy_skill",
                status=AtomicSkillStatus.RETRYABLE_FAILURE,
                success=False,
                duration_s=0.0,
            )

    def test_cancel_is_terminal_and_close_guards_future_runs(self) -> None:
        skill = _DummySkill(clock=ManualClock())
        cancelled = skill.cancel("exec-c", reason="user_abort")
        self.assertEqual(AtomicSkillStatus.CANCELLED, cancelled.status)
        self.assertEqual(AtomicSkillFailureCode.CANCELLED, cancelled.failure_code)
        self.assertEqual(cancelled, skill.run(_DummyRequest(execution_id="exec-c")))

        skill.close()
        skill.close()
        with self.assertRaises(RuntimeError):
            skill.run(_DummyRequest(execution_id="exec-after-close"))


if __name__ == "__main__":
    unittest.main()
