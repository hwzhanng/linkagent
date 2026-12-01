"""Phase-3 Evolutionary Search (K-candidate x dev_seeds matrix search) for hard tasks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from module.agent import BaseChatModel
from module.skills.library import SkillLibraryStore
from proto.greenhouse import GreenhouseTaskSpec
from .evaluator import BatchEvalResult, SplitEvaluator
from .strategy import (
    _PROGRAM_HARVEST_SORT_ONE_STANDALONE,
    _PROGRAM_LOCATE_RIPE,
    _PROGRAM_MULTI_SORT_STANDALONE,
    _PROGRAM_PICK_OCCLUDED,
    _extract_json_object,
)


@dataclass(frozen=True, slots=True)
class EvoCandidateResult:
    label: str
    code: str
    eval_result: BatchEvalResult

    @property
    def score(self) -> tuple[float, float]:
        # Higher pass_rate first; fewer mean_steps breaks ties
        return (self.eval_result.pass_rate, -self.eval_result.mean_steps)

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "pass_count": self.eval_result.pass_count,
            "total_count": self.eval_result.total_count,
            "pass_rate": round(self.eval_result.pass_rate, 4),
            "mean_steps": round(self.eval_result.mean_steps, 2),
            "non_privileged_audit_ok": self.eval_result.non_privileged_audit_ok,
            "failure_clusters": [c.as_dict() for c in self.eval_result.failure_clusters],
        }


@dataclass(frozen=True, slots=True)
class EvoIterationSummary:
    iteration: int
    candidates: tuple[EvoCandidateResult, ...]
    best_label: str
    best_pass_rate: float
    improvement_over_prev: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "best_label": self.best_label,
            "best_pass_rate": round(self.best_pass_rate, 4),
            "improvement_over_prev": round(self.improvement_over_prev, 4),
            "candidates": [c.as_dict() for c in self.candidates],
        }


@dataclass(frozen=True, slots=True)
class EvoSearchResult:
    task_id: str
    stop_reason: str  # "solved" | "max_iterations" | "plateau"
    iterations_completed: int
    best_code: str
    best_code_path: Path
    best_dev_result: BatchEvalResult
    history: tuple[EvoIterationSummary, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "stop_reason": self.stop_reason,
            "iterations_completed": self.iterations_completed,
            "best_code_path": str(self.best_code_path),
            "best_dev_pass_rate": round(self.best_dev_result.pass_rate, 4),
            "history": [h.as_dict() for h in self.history],
        }


@runtime_checkable
class EvoCandidateGenerator(Protocol):
    """Produces K diverse candidate programs for one EvoSearch iteration."""

    def generate_candidates(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        seed_candidate_code: str,
        previous_summary: EvoIterationSummary | None,
        iteration: int,
        k: int,
    ) -> list[tuple[str, str]]: ...


class LlmEvoCandidateGenerator:
    """Generates diverse K candidate programs via ``BaseChatModel``."""

    def __init__(self, model: BaseChatModel, *, allowed_primitives: Sequence[str]) -> None:
        self._model = model
        self._allowed_primitives = tuple(sorted(allowed_primitives))

    def generate_candidates(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        seed_candidate_code: str,
        previous_summary: EvoIterationSummary | None,
        iteration: int,
        k: int,
    ) -> list[tuple[str, str]]:
        self._model.reset()
        prev_txt = (
            "None (first iteration)"
            if previous_summary is None
            else json.dumps(previous_summary.as_dict(), ensure_ascii=False)
        )
        prompt = (
            f"EvoSearch Iteration {iteration}: generate {max(1, k - 1)} DIVERSE candidate Python programs "
            "(beyond candidate_A which is seeded verbatim) using distinct manipulation/search strategies.\n"
            f"Allowed primitives: {', '.join(self._allowed_primitives)}\n"
            f"Task: {json.dumps(task_spec.as_dict(), ensure_ascii=False)}\n"
            f"Previous matrix summary: {prev_txt}\n"
            f"Current best (candidate_A):\n```python\n{seed_candidate_code}\n```\n\n"
            f"{library_store.render_agent_brief()}\n\n"
            'Respond ONLY with JSON: {"candidates": [{"label": "candidate_B", "code": "..."}]}'
        )
        turn = self._model.invoke(({"role": "user", "content": prompt},), ())
        data = _extract_json_object(str(turn.content))
        out: list[tuple[str, str]] = [("candidate_A", seed_candidate_code)]
        for idx, item in enumerate(data.get("candidates") or (), start=1):
            if len(out) >= k:
                break
            label = str(item.get("label") or f"candidate_{chr(ord('A') + idx)}")
            out.append((label, str(item["code"])))
        return out


class DeterministicEvoCandidateGenerator:
    """Offline K-candidate generator exercising strategy diversity & matrix selection."""

    def generate_candidates(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        library_store: SkillLibraryStore,
        seed_candidate_code: str,
        previous_summary: EvoIterationSummary | None,
        iteration: int,
        k: int,
    ) -> list[tuple[str, str]]:
        del previous_summary
        promoted = {s.skill_id for s in library_store.list_promoted_executables()}
        candidates: list[tuple[str, str]] = [("candidate_A", seed_candidate_code)]

        if task_spec.goal_type == "locate_ripe":
            variants = [_PROGRAM_LOCATE_RIPE]
        elif task_spec.goal_type in {"pick_ripe", "pick_occluded"}:
            variants = [
                # Variant B: slightly stronger force but still safe (0.85) + side view
                _PROGRAM_PICK_OCCLUDED.replace("grip_force=0.75", "grip_force=0.85"),
                # Variant C: standard calibrated 0.75
                _PROGRAM_PICK_OCCLUDED,
            ]
        elif task_spec.goal_type == "harvest_and_sort_one":
            variants = [
                _PROGRAM_HARVEST_SORT_ONE_STANDALONE,
                _PROGRAM_HARVEST_SORT_ONE_STANDALONE.replace("grip_force=0.75", "grip_force=0.80"),
            ]
        else:
            variants = []
            if "harvest_and_sort_batch" in promoted:
                variants.append(
                    "ctx = get_task_context()\n"
                    "result = harvest_and_sort_batch("
                    "zones=ctx['target_zones'], "
                    "required_grades=ctx['required_grades'], "
                    "target_count=ctx['target_count'])\n"
                )
            variants.append(_PROGRAM_MULTI_SORT_STANDALONE)
            variants.append(
                _PROGRAM_MULTI_SORT_STANDALONE.replace("search_bay in (2, 5, 10, 15)", "search_bay in (1, 4, 8, 12, 16)")
            )

        # On iteration 0, also include one intentionally conservative variant to verify matrix ranking
        if iteration == 0:
            variants.insert(
                0,
                seed_candidate_code.replace("grip_force=1.25", "grip_force=0.60"),
            )

        for idx, code in enumerate(variants, start=1):
            if len(candidates) >= k:
                break
            label = f"candidate_{chr(ord('A') + idx)}"
            candidates.append((label, code))
        return candidates


class EvoSearchEngine:
    """ASPIRE-style multi-candidate evolutionary search with solved/max-iter/plateau stops."""

    def __init__(
        self,
        *,
        evaluator: SplitEvaluator,
        generator: EvoCandidateGenerator,
        k_candidates: int = 4,
        max_iterations: int = 5,
        target_rate: float = 0.85,
        min_improvement: float = 0.05,
        plateau_patience: int = 2,
    ) -> None:
        self._evaluator = evaluator
        self._generator = generator
        self._k = max(2, int(k_candidates))
        self._max_iterations = max(1, int(max_iterations))
        self._target_rate = float(target_rate)
        self._min_improvement = float(min_improvement)
        self._plateau_patience = max(1, int(plateau_patience))

    def run(
        self,
        *,
        task_spec: GreenhouseTaskSpec,
        seed_code: str,
        library_store: SkillLibraryStore,
        dev_seeds: Sequence[int],
        output_dir: Path,
    ) -> EvoSearchResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        history: list[EvoIterationSummary] = []
        best_code = seed_code
        best_eval: BatchEvalResult | None = None
        prev_best_rate = -1.0
        stagnant_rounds = 0
        stop_reason = "max_iterations"

        for iteration in range(self._max_iterations):
            iter_dir = output_dir / f"iter_{iteration:02d}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            cand_pairs = self._generator.generate_candidates(
                task_spec=task_spec,
                library_store=library_store,
                seed_candidate_code=best_code,
                previous_summary=history[-1] if history else None,
                iteration=iteration,
                k=self._k,
            )

            evaluated: list[EvoCandidateResult] = []
            for label, code in cand_pairs:
                cdir = iter_dir / label
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "code.py").write_text(code, encoding="utf-8")
                ev = self._evaluator.evaluate_program(
                    task_spec=task_spec,
                    program_source=code,
                    seeds=dev_seeds,
                    partition="dev",
                    output_root=cdir / "eval",
                    library_store=library_store,
                    record_keyframes=False,
                )
                evaluated.append(EvoCandidateResult(label=label, code=code, eval_result=ev))

            valid_cands = [c for c in evaluated if c.eval_result.non_privileged_audit_ok]
            winner = (
                max(valid_cands, key=lambda c: c.score)
                if valid_cands
                else evaluated[0]
            )
            improvement = (
                winner.eval_result.pass_rate
                if prev_best_rate < 0
                else winner.eval_result.pass_rate - prev_best_rate
            )

            if best_eval is None or winner.score > (
                best_eval.pass_rate,
                -best_eval.mean_steps,
            ):
                best_code = winner.code
                best_eval = winner.eval_result

            summary = EvoIterationSummary(
                iteration=iteration,
                candidates=tuple(evaluated),
                best_label=winner.label,
                best_pass_rate=winner.eval_result.pass_rate,
                improvement_over_prev=improvement,
            )
            history.append(summary)
            (iter_dir / "iter_summary.json").write_text(
                json.dumps(summary.as_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            if best_eval.pass_rate >= self._target_rate:
                stop_reason = "solved"
                break

            if prev_best_rate >= 0.0:
                if improvement < self._min_improvement:
                    stagnant_rounds += 1
                else:
                    stagnant_rounds = 0
                if stagnant_rounds >= self._plateau_patience:
                    stop_reason = "plateau"
                    break
            prev_best_rate = best_eval.pass_rate

        assert best_eval is not None
        best_path = output_dir / "evosearch_best_code.py"
        best_path.write_text(best_code, encoding="utf-8")
        return EvoSearchResult(
            task_id=task_spec.task_id,
            stop_reason=stop_reason,
            iterations_completed=len(history),
            best_code=best_code,
            best_code_path=best_path,
            best_dev_result=best_eval,
            history=tuple(history),
        )


__all__ = [
    "DeterministicEvoCandidateGenerator",
    "EvoCandidateGenerator",
    "EvoCandidateResult",
    "EvoIterationSummary",
    "EvoSearchEngine",
    "EvoSearchResult",
    "LlmEvoCandidateGenerator",
]
