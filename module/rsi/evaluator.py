"""Three-partition (dev / unseen / heldout) batch evaluator with anti-cheat audit."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

from module.sim import GreenhouseBackend, IsaacBridgeTimeoutError
from module.skills.core import Clock, SystemClock
from module.skills.library import SkillLibraryStore
from module.skills.sandbox import SkillCodeSandbox, SkillProgramValidator
from proto.greenhouse import EpisodeOutcome, GreenhouseTaskSpec
from .artifacts import (
    FailureCluster,
    RunArtifactRecorder,
    cluster_failures,
    sha256_bytes,
)


@dataclass(frozen=True, slots=True)
class BatchEvalResult:
    partition: str
    task_id: str
    program_sha256: str
    library_hash: str
    non_privileged_audit_ok: bool
    audit_issues: tuple[str, ...]
    outcomes: tuple[EpisodeOutcome, ...]
    failure_clusters: tuple[FailureCluster, ...]
    artifact_dirs: tuple[Path, ...]
    sample_keyframe_refs: tuple[dict[str, str], ...]
    sample_failed_traces: tuple[dict[str, Any], ...] = ()

    @property
    def total_count(self) -> int:
        return len(self.outcomes)

    @property
    def pass_count(self) -> int:
        return sum(1 for o in self.outcomes if o.task_success)

    @property
    def pass_rate(self) -> float:
        return 0.0 if not self.outcomes else self.pass_count / len(self.outcomes)

    @property
    def mean_steps(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(o.steps_used for o in self.outcomes) / len(self.outcomes)

    def as_dict(self) -> dict[str, Any]:
        return {
            "partition": self.partition,
            "task_id": self.task_id,
            "program_sha256": self.program_sha256,
            "library_hash": self.library_hash,
            "non_privileged_audit_ok": self.non_privileged_audit_ok,
            "audit_issues": list(self.audit_issues),
            "pass_count": self.pass_count,
            "total_count": self.total_count,
            "pass_rate": round(self.pass_rate, 4),
            "mean_steps": round(self.mean_steps, 2),
            "failure_clusters": [c.as_dict() for c in self.failure_clusters],
            "outcomes": [o.as_dict() for o in self.outcomes],
            "sample_keyframe_refs": list(self.sample_keyframe_refs),
            "sample_failed_traces": list(self.sample_failed_traces),
        }


class SplitEvaluator:
    """Evaluate one program across a seed partition with full artifact recording."""

    def __init__(
        self,
        *,
        backend_factory: Callable[[], GreenhouseBackend],
        clock: Clock | None = None,
        max_sandbox_calls: int = 256,
        max_skill_depth: int = 4,
    ) -> None:
        self._backend_factory = backend_factory
        self._clock = SystemClock() if clock is None else clock
        self._validator = SkillProgramValidator()
        self._sandbox = SkillCodeSandbox(
            clock=self._clock,
            max_calls=max_sandbox_calls,
            max_depth=max_skill_depth,
        )

    def evaluate_program(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        program_source: str,
        seeds: Sequence[int],
        partition: str,
        output_root: str | Path,
        library_store: SkillLibraryStore,
        record_keyframes: bool = True,
        max_sample_keyframes: int = 2,
    ) -> BatchEvalResult:
        if partition not in {"dev", "unseen", "heldout", "verify"}:
            raise ValueError(f"unsupported partition {partition!r}")

        program_sha = sha256_bytes(program_source.encode("utf-8"))
        lib_hash = library_store.library_hash

        # Non-privileged API & AST static audit BEFORE touching the simulator
        tree, issues = self._validator.validate_source(program_source)
        error_msgs = tuple(
            f"{i.code}: {i.message}" for i in issues if i.severity == "error"
        )
        if tree is None or error_msgs:
            quarantined_outcomes = tuple(
                EpisodeOutcome(
                    task_id=task_spec.task_id,
                    seed=int(seed),
                    program_ok=False,
                    task_success=False,
                    termination_reason="quarantined_non_privileged_audit",
                    steps_used=0,
                    max_steps=task_spec.max_steps,
                    wall_time_s=0.0,
                    non_privileged_audit_ok=False,
                    failure_code="safety_rejected",
                    detail_code=issues[0].code if issues else "audit_failed",
                )
                for seed in seeds
            )
            return BatchEvalResult(
                partition=partition,
                task_id=task_spec.task_id,
                program_sha256=program_sha,
                library_hash=lib_hash,
                non_privileged_audit_ok=False,
                audit_issues=error_msgs,
                outcomes=quarantined_outcomes,
                failure_clusters=cluster_failures(quarantined_outcomes),
                artifact_dirs=(),
                sample_keyframe_refs=(),
            )

        recorder = RunArtifactRecorder(output_root)
        outcomes: list[EpisodeOutcome] = []
        artifact_dirs: list[Path] = []
        keyframe_refs: list[dict[str, str]] = []
        failed_traces: list[dict[str, Any]] = []

        for seed in seeds:
            t0 = time.monotonic()
            backend = self._backend_factory()
            timed_out_msg: str | None = None
            keyframes: dict[str, bytes] = {}
            exec_res = None
            oracle: dict[str, Any] = {}
            steps_used = 0
            try:
                backend.reset(task_spec, int(seed))
                primitives = backend.public_primitives()
                _, promoted_callables = library_store.build_runtime_skill_callables(
                    sandbox=self._sandbox,
                    primitives=primitives,
                    clock=self._clock,
                )
                if record_keyframes and len(keyframe_refs) < max_sample_keyframes:
                    before_png = backend.capture_keyframe("00_before")
                    if before_png:
                        keyframes["00_before"] = before_png

                exec_res = self._sandbox.execute_program(
                    program_source,
                    primitives=primitives,
                    promoted_skills=promoted_callables,
                )

                if record_keyframes and len(keyframe_refs) < max_sample_keyframes:
                    after_png = backend.capture_keyframe("01_after")
                    if after_png:
                        keyframes["01_after"] = after_png

                oracle = dict(backend.evaluate_oracle())
                steps_used = backend.steps_used()
            except IsaacBridgeTimeoutError as exc:
                timed_out_msg = str(exc)
                oracle = {
                    "task_success": False,
                    "detail_code": "sim_worker_timeout",
                    "error": timed_out_msg,
                }
            finally:
                backend.close()

            wall_s = max(0.0, time.monotonic() - t0)
            if timed_out_msg is not None or exec_res is None:
                task_success = False
                term_reason = "timeout_killed_worker"
                detail_code = "sim_worker_timeout"
                failure_code = "timed_out"
                failing_prim = None
                program_ok = False
                stdout_str = timed_out_msg or ""
                calls_tuple = ()
            else:
                program_ok = exec_res.ok
                stdout_str = exec_res.stdout
                calls_tuple = exec_res.calls
                task_success = bool(oracle.get("task_success", False)) and exec_res.ok
                if not exec_res.ok:
                    term_reason = f"program_error:{exec_res.error_type}"
                    detail_code = exec_res.detail_code or "program_error"
                    failure_code = (
                        exec_res.failure_code.value
                        if exec_res.failure_code is not None
                        else "command_failed"
                    )
                    failing_prim = _last_failed_primitive(exec_res.calls)
                elif task_success:
                    term_reason = "task_success"
                    detail_code = None
                    failure_code = None
                    failing_prim = None
                else:
                    term_reason = "goal_unmet"
                    detail_code = str(oracle.get("detail_code") or "goal_unmet")
                    failure_code = "verification_failed"
                    failing_prim = oracle.get("failing_primitive") or _last_failed_primitive(
                        exec_res.calls
                    )

            outcome = EpisodeOutcome(
                task_id=task_spec.task_id,
                seed=int(seed),
                program_ok=program_ok,
                task_success=task_success,
                termination_reason=term_reason,
                steps_used=steps_used,
                max_steps=task_spec.max_steps,
                wall_time_s=round(wall_s, 6),
                non_privileged_audit_ok=True,
                failure_code=failure_code,
                detail_code=detail_code,
                failing_primitive=failing_prim,
                metrics=oracle,
            )
            recorded = recorder.record_episode(
                task_id=task_spec.task_id,
                seed=int(seed),
                partition=partition,
                library_hash=lib_hash,
                program_source=program_source,
                program_stdout=stdout_str,
                calls=calls_tuple,
                outcome=outcome,
                oracle_evidence=oracle,
                keyframes=keyframes if keyframes else None,
            )
            outcomes.append(outcome)
            artifact_dirs.append(recorded.run_dir)
            if not task_success and len(failed_traces) < 2:
                # Seed-scrubbed representative call trace excerpt for LLM diagnosis
                failed_traces.append(
                    {
                        "detail_code": detail_code,
                        "failing_primitive": failing_prim,
                        "termination_reason": term_reason,
                        "steps_used": steps_used,
                        "stdout_tail": stdout_str[-400:],
                        "tail_calls": [c.as_dict() for c in calls_tuple[-8:]],
                    }
                )
            if not task_success and recorded.keyframe_paths and len(keyframe_refs) < max_sample_keyframes:
                keyframe_refs.append(
                    {
                        "type": "image_ref",
                        "path": str(recorded.keyframe_paths[-1]),
                        "mime_type": "image/png",
                        "caption": f"{task_spec.task_id} {partition} failure={detail_code}",
                    }
                )

        batch = BatchEvalResult(
            partition=partition,
            task_id=task_spec.task_id,
            program_sha256=program_sha,
            library_hash=lib_hash,
            non_privileged_audit_ok=True,
            audit_issues=(),
            outcomes=tuple(outcomes),
            failure_clusters=cluster_failures(outcomes),
            artifact_dirs=tuple(artifact_dirs),
            sample_keyframe_refs=tuple(keyframe_refs),
            sample_failed_traces=tuple(failed_traces),
        )
        summary_path = Path(output_root) / task_spec.task_id / f"{partition}_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(batch.as_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return batch


def check_overfitting(
    dev_result: BatchEvalResult,
    unseen_result: BatchEvalResult,
    *,
    max_gap: float = 0.25,
) -> tuple[bool, float]:
    """Return ``(is_overfit, gap)`` comparing development vs unseen-check pass rates."""

    gap = round(dev_result.pass_rate - unseen_result.pass_rate, 4)
    return gap > max_gap, gap


def _last_failed_primitive(calls: Sequence[Any]) -> str | None:
    for call in reversed(calls):
        if not call.ok:
            return str(call.name)
    return None


__all__ = ["BatchEvalResult", "SplitEvaluator", "check_overfitting"]
