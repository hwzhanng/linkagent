"""ASPIRE BEHAVIOR-1K Isaac Sim protocol: block-by-block long-horizon policy growth.

In large-scale Isaac Sim environments (120+ plants, 1,200+ tomatoes, sorting workbench),
long-horizon tasks cannot always be authored in one shot because distant clusters and
occlusions are not visible at reset. This module implements ASPIRE's ``behavior/SKILL.md``
protocol:
  1. Write ``# Code block N`` against the *actual observed state* from block N-1.
  2. Replay the accumulated ``policy.py`` from a fresh reset.
  3. Record observed state, call traces, and keyframes.
  4. Stop as soon as the host oracle confirms ``task_success`` or ``max_blocks`` is spent.
  5. For Stage 2 evaluation, freeze the Skill Library snapshot and run fresh block-by-block
     agents on unseen seeds to measure true library transfer rather than single-program replay.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from module.agent import BaseChatModel
from module.sim import GreenhouseBackend, PUBLIC_PRIMITIVE_NAMES
from module.skills.core import Clock, SystemClock
from module.skills.library import SkillLibraryStore
from module.skills.sandbox import SkillProgramValidator
from proto.greenhouse import EpisodeOutcome, GreenhouseTaskSpec
from .evaluator import SplitEvaluator
from .strategy import _invoke_json_with_repair


@dataclass(frozen=True, slots=True)
class BlockAttemptRecord:
    block_index: int
    block_note: str
    block_code: str
    outcome: EpisodeOutcome
    observed_tail_calls: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "block_note": self.block_note,
            "task_success": self.outcome.task_success,
            "program_ok": self.outcome.program_ok,
            "steps_used": self.outcome.steps_used,
            "detail_code": self.outcome.detail_code,
            "observed_tail_calls": list(self.observed_tail_calls),
        }


@dataclass(frozen=True, slots=True)
class BlockGrowthResult:
    task_id: str
    seed: int
    succeeded: bool
    blocks_used: int
    policy_path: Path
    library_hash: str
    attempts: tuple[BlockAttemptRecord, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "succeeded": self.succeeded,
            "blocks_used": self.blocks_used,
            "policy_path": str(self.policy_path),
            "library_hash": self.library_hash,
            "attempts": [a.as_dict() for a in self.attempts],
        }


@runtime_checkable
class BlockGrowthStrategy(Protocol):
    """Generates the next incremental code block given observed state from prior blocks."""

    def next_block(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        accumulated_policy: str,
        block_index: int,
        last_attempt: BlockAttemptRecord | None,
        sample_keyframe_refs: Sequence[Mapping[str, str]],
    ) -> tuple[str, str]:
        """Return ``(block_code, note)`` to append to ``policy.py``."""


class LlmBlockGrowthStrategy:
    """LLM/VLM strategy that grows a long-horizon Isaac Sim policy block by block."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        allowed_primitives: Sequence[str] = tuple(sorted(PUBLIC_PRIMITIVE_NAMES)),
        max_format_retries: int = 2,
    ) -> None:
        self._model = model
        self._allowed_primitives = tuple(sorted(allowed_primitives))
        self._max_format_retries = max(0, int(max_format_retries))
        self._validator = SkillProgramValidator()

    def next_block(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        accumulated_policy: str,
        block_index: int,
        last_attempt: BlockAttemptRecord | None,
        sample_keyframe_refs: Sequence[Mapping[str, str]],
    ) -> tuple[str, str]:
        obs_txt = (
            "Initial reset (no blocks run yet)."
            if last_attempt is None
            else json.dumps(last_attempt.as_dict(), ensure_ascii=False)
        )
        prompt = (
            f"Block-by-Block Long-Horizon Growth (Code block {block_index}).\n"
            "Write ONLY the next small Python code block to APPEND to policy.py based on what "
            "actually happened in the last run. Reuse promoted skills whenever applicable.\n"
            f"Allowed primitives: {', '.join(self._allowed_primitives)}\n"
            f"Task: {json.dumps(task_spec.as_dict(), ensure_ascii=False)}\n"
            f"Last observed execution: {obs_txt}\n"
            f"Accumulated policy so far:\n```python\n{accumulated_policy or '# empty'}\n```\n\n"
            f"{library_store.render_agent_brief()}\n\n"
            'Respond ONLY with JSON: {"block_code": "...", "note": "..."}'
        )
        msg: dict[str, Any] = {"role": "user", "content": prompt}
        if sample_keyframe_refs:
            msg["image_refs"] = list(sample_keyframe_refs)
        data = _invoke_json_with_repair(
            self._model,
            initial_user_message=msg,
            required_code_key="block_code",
            validator=self._validator,
            max_retries=self._max_format_retries,
        )
        return str(data["block_code"]), str(data.get("note", f"block {block_index}"))


class DeterministicBlockGrowthStrategy:
    """Offline staged block-growth strategy demonstrating observed-state accumulation."""

    def next_block(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        accumulated_policy: str,
        block_index: int,
        last_attempt: BlockAttemptRecord | None,
        sample_keyframe_refs: Sequence[Mapping[str, str]],
    ) -> tuple[str, str]:
        del accumulated_policy, last_attempt, sample_keyframe_refs
        promoted = {s.skill_id for s in library_store.list_promoted_executables()}

        # If high-level composite skill is already promoted in the frozen library, solve in 1 block!
        if (
            task_spec.goal_type in {"harvest_and_sort_one", "multi_grade_sort", "batch_harvest_and_sort"}
            and "harvest_and_sort_batch" in promoted
        ):
            code = (
                "ctx = get_task_context()\n"
                "result = harvest_and_sort_batch("
                "zones=ctx['target_zones'], "
                "required_grades=ctx['required_grades'], "
                "target_count=ctx['target_count'])\n"
            )
            return code, "invoke promoted composite skill harvest_and_sort_batch"

        # Otherwise grow long-horizon policy incrementally block by block:
        # Block 1: locate & inspect first target zone
        if block_index == 1:
            code = (
                "ctx = get_task_context()\n"
                "zones = ctx['target_zones']\n"
                "grades = list(ctx['required_grades'])\n"
                "plan = [grades[i % len(grades)] for i in range(ctx['target_count'])]\n"
                "navigate_to_zone(zones[0], bay_index=2)\n"
                "probe_scan = scan_zone(zones[0], min_ripeness=0.0, max_results=16)\n"
                "result = {'stage': 'explored', 'seen': len(probe_scan.get('tomatoes', []))}\n"
            )
            return code, "explore target zone and build grade plan"

        # Block 2: pick first target (using promoted skill if present, else adaptive scan+side-view)
        if block_index == 2:
            if "pick_tomato_adaptive" in promoted:
                code = (
                    "picked_first = pick_tomato_adaptive(zone_id=zones[0], desired_grade=plan[0], allow_occluded=True)\n"
                    "result = {'stage': 'picked_first', 'picked': picked_first}\n"
                )
                return code, "pick first tomato via promoted pick_tomato_adaptive"
            code = (
                "def classify_item(item):\n"
                "    if item['observed_defect'] or item['estimated_ripeness'] < 0.65:\n"
                "        return 'defect'\n"
                "    if item['estimated_ripeness'] >= 0.80 and item['estimated_diameter_mm'] >= 50.0:\n"
                "        return 'grade_a'\n"
                "    return 'grade_b'\n"
                "def pick_grade(z_id, g):\n"
                "    for bay in (2, 5, 10, 15):\n"
                "        navigate_to_zone(z_id, bay_index=bay)\n"
                "        sc = scan_zone(z_id, min_ripeness=0.0, max_results=32)\n"
                "        for item in sc.get('tomatoes', []):\n"
                "            if classify_item(item) != g:\n"
                "                continue\n"
                "            navigate_to_zone(z_id, bay_index=item['bay_index'])\n"
                "            axis = [1.0, 0.0, 0.0]\n"
                "            if item['front_occlusion'] > 0.55:\n"
                "                insp = inspect_cluster(item['cluster_id'], viewpoint='side_left')\n"
                "                for m in insp.get('tomatoes', []):\n"
                "                    if m['tomato_id'] == item['tomato_id']:\n"
                "                        axis = m['recommended_approach_axis']\n"
                "            if check_reachability(item['tomato_id'], approach_axis=axis).get('reachable'):\n"
                "                res = pick_tomato(item['tomato_id'], approach_axis=axis, grip_force=0.75)\n"
                "                if res.get('ok'):\n"
                "                    return res\n"
                "    return {'ok': False}\n"
                "picked_first = pick_grade(zones[0], plan[0])\n"
                "result = {'stage': 'picked_first', 'picked': picked_first}\n"
            )
            return code, "pick first tomato with side-view occlusion handling"

        # Block 3: sort held tomato + finish remaining planned items onto workbench
        if "sort_held_tomato_to_workbench" in promoted and "pick_tomato_adaptive" in promoted:
            code = (
                "placed = [sort_held_tomato_to_workbench()]\n"
                "for idx in range(1, len(plan)):\n"
                "    z_id = zones[idx % len(zones)]\n"
                "    p = pick_tomato_adaptive(zone_id=z_id, desired_grade=plan[idx], allow_occluded=True)\n"
                "    if p.get('ok'):\n"
                "        placed.append(sort_held_tomato_to_workbench())\n"
                "result = {'stage': 'sorted_all', 'placed': len(placed)}\n"
            )
            return code, "sort held tomato and complete batch via promoted skills"

        code = (
            "def sort_held():\n"
            "    h = get_robot_state().get('holding')\n"
            "    if h is None:\n"
            "        return {'ok': False}\n"
            "    if h['observed_defect'] or h['estimated_ripeness'] < 0.65:\n"
            "        b = 'bin_defect'\n"
            "    elif h['estimated_ripeness'] >= 0.80 and h['estimated_diameter_mm'] >= 50.0:\n"
            "        b = 'bin_grade_a'\n"
            "    else:\n"
            "        b = 'bin_grade_b'\n"
            "    navigate_to_workbench()\n"
            "    return place_in_bin(b)\n"
            "placed = [sort_held()]\n"
            "for idx in range(1, len(plan)):\n"
            "    z_id = zones[idx % len(zones)]\n"
            "    if pick_grade(z_id, plan[idx]).get('ok'):\n"
            "        placed.append(sort_held())\n"
            "result = {'stage': 'sorted_all', 'placed': len(placed)}\n"
        )
        return code, "classify and sort held tomato plus remaining targets"


class BlockByBlockRunner:
    """Executes ASPIRE's block-by-block long-horizon growth protocol for one or more seeds."""

    def __init__(
        self,
        *,
        backend_factory: Callable[[], GreenhouseBackend],
        strategy: BlockGrowthStrategy | None = None,
        max_blocks: int = 5,
        clock: Clock | None = None,
    ) -> None:
        self._clock = SystemClock() if clock is None else clock
        self._evaluator = SplitEvaluator(
            backend_factory=backend_factory,
            clock=self._clock,
        )
        self._strategy: BlockGrowthStrategy = strategy or DeterministicBlockGrowthStrategy()
        self._max_blocks = max(1, int(max_blocks))

    def grow_seed(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        seed: int,
        library_store: SkillLibraryStore,
        seed_dir: str | Path,
        partition: str = "dev",
    ) -> BlockGrowthResult:
        out = Path(seed_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        policy_path = out / "policy.py"

        blocks: list[str] = []
        attempts: list[BlockAttemptRecord] = []
        last_attempt: BlockAttemptRecord | None = None
        last_keyframes: tuple[dict[str, str], ...] = ()
        succeeded = False

        for b_idx in range(1, self._max_blocks + 1):
            accumulated = "\n\n".join(blocks)
            block_code, note = self._strategy.next_block(
                task_spec=task_spec,
                library_store=library_store,
                accumulated_policy=accumulated,
                block_index=b_idx,
                last_attempt=last_attempt,
                sample_keyframe_refs=last_keyframes,
            )
            block_text = f"# Code block {b_idx}: {note}\n{block_code.strip()}"
            blocks.append(block_text)
            full_policy = "\n\n".join(blocks) + "\n"
            policy_path.write_text(full_policy, encoding="utf-8")

            ev = self._evaluator.evaluate_program(
                task_spec=task_spec,
                program_source=full_policy,
                seeds=(seed,),
                partition=partition,
                output_root=out / "attempts" / f"block_{b_idx:02d}",
                library_store=library_store,
                record_keyframes=True,
            )
            outcome = ev.outcomes[0]
            tail_calls = (
                tuple(ev.sample_failed_traces[0]["tail_calls"])
                if ev.sample_failed_traces
                else ()
            )
            rec = BlockAttemptRecord(
                block_index=b_idx,
                block_note=note,
                block_code=block_code,
                outcome=outcome,
                observed_tail_calls=tail_calls,
            )
            attempts.append(rec)
            last_attempt = rec
            last_keyframes = ev.sample_keyframe_refs
            if outcome.task_success:
                succeeded = True
                break

        summary_md = (
            f"# Block-by-Block Seed Summary ({task_spec.task_id}, seed={seed})\n\n"
            f"- Library hash: `{library_store.library_hash}`\n"
            f"- Succeeded: **{succeeded}** in {len(attempts)} block(s)\n"
            f"- Final steps used: {attempts[-1].outcome.steps_used if attempts else 0}/{task_spec.max_steps}\n"
        )
        (out / "seed-summary.md").write_text(summary_md, encoding="utf-8")
        return BlockGrowthResult(
            task_id=task_spec.task_id,
            seed=seed,
            succeeded=succeeded,
            blocks_used=len(attempts),
            policy_path=policy_path,
            library_hash=library_store.library_hash,
            attempts=tuple(attempts),
        )

    def evaluate_frozen_library_agentic(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        seeds: Sequence[int],
        library_store: SkillLibraryStore,
        eval_root: str | Path,
    ) -> dict[str, Any]:
        """ASPIRE BEHAVIOR Stage 2: freeze library snapshot and test fresh block agents per seed."""

        root = Path(eval_root).expanduser().resolve()
        frozen_dir, manifest_sha = library_store.freeze_snapshot(root / "skill-library-frozen")
        frozen_store = SkillLibraryStore(
            frozen_dir,
            allowed_primitives=library_store.allowed_primitives,
        )
        results: list[BlockGrowthResult] = []
        for seed in seeds:
            res = self.grow_seed(
                task_spec=task_spec,
                seed=int(seed),
                library_store=frozen_store,
                seed_dir=root / f"seed_{int(seed):04d}",
                partition="heldout",
            )
            results.append(res)
        passes = sum(1 for r in results if r.succeeded)
        mean_blocks = (
            sum(r.blocks_used for r in results) / len(results) if results else 0.0
        )
        payload = {
            "task_id": task_spec.task_id,
            "frozen_library_hash": frozen_store.library_hash,
            "frozen_manifest_sha256": manifest_sha,
            "passes": passes,
            "total": len(results),
            "pass_rate": round(passes / len(results), 4) if results else 0.0,
            "mean_blocks_used": round(mean_blocks, 2),
            "seeds": [r.as_dict() for r in results],
        }
        (root / "stage2_agentic_report.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return payload


__all__ = [
    "BlockAttemptRecord",
    "BlockByBlockRunner",
    "BlockGrowthResult",
    "BlockGrowthStrategy",
    "DeterministicBlockGrowthStrategy",
    "LlmBlockGrowthStrategy",
]
