"""Dynamic skill-aware Task connecting TopAgent/AgentRuntime to the RSI Skill Library."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from module.agent import AgentTool, RecoverableToolError
from module.runtime import RuntimeContext
from module.sim import (
    GreenhouseBackend,
    IsaacSimBridgeBackend,
    MockGreenhouseBackend,
    PUBLIC_PRIMITIVE_NAMES,
    build_greenhouse_task_suite,
)
from module.skills.core import SystemClock
from module.skills.library import ExecutableSkillEntry, SkillLibraryStore
from module.skills.sandbox import (
    SandboxedCompositeSkill,
    SkillCodeSandbox,
    SkillExecutionRequest,
)
from proto import Observation
from proto.greenhouse import GreenhouseTaskSpec
from task._base_task import BaseTask


class RsiGreenhouseTask(BaseTask):
    """Run one greenhouse task while dynamically exposing all promoted RSI skills as AgentTools."""

    def __init__(
        self,
        *,
        task_id: str,
        skill_library_dir: str,
        seed: int = 51,
        backend_type: str = "mock_greenhouse",
        isaac_worker_command: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        suite = {t.task_id: t for t in build_greenhouse_task_suite()}
        if task_id not in suite:
            choices = ", ".join(sorted(suite))
            raise ValueError(f"unknown greenhouse task_id {task_id!r}; available: {choices}")
        if backend_type not in {"mock_greenhouse", "isaac_bridge"}:
            raise ValueError(
                f"unsupported backend_type {backend_type!r}; use 'mock_greenhouse' or 'isaac_bridge'"
            )
        if backend_type == "isaac_bridge" and not isaac_worker_command:
            raise ValueError("isaac_worker_command is required for backend_type='isaac_bridge'")

        self._task_spec: GreenhouseTaskSpec = suite[task_id]
        self._seed = int(seed)
        self._library = SkillLibraryStore(
            Path(skill_library_dir),
            allowed_primitives=PUBLIC_PRIMITIVE_NAMES,
        )
        self._clock = SystemClock()
        self._sandbox = SkillCodeSandbox(clock=self._clock)
        self._backend: GreenhouseBackend = (
            MockGreenhouseBackend()
            if backend_type == "mock_greenhouse"
            else IsaacSimBridgeBackend(
                list(isaac_worker_command or ()),
                fresh_process_per_episode=True,
            )
        )
        self._backend.reset(self._task_spec, self._seed)
        self._exec_counter = 0

    @property
    def task_spec(self) -> GreenhouseTaskSpec:
        return self._task_spec

    @property
    def library_store(self) -> SkillLibraryStore:
        return self._library

    def build_prompt(self) -> str:
        return (
            "You control a greenhouse harvesting and sorting robot.\n"
            f"Task ({self._task_spec.task_id}): {self._task_spec.description}\n"
            "Prefer calling promoted composite skills when their trigger matches, "
            "and fall back to low-level primitives only when needed.\n\n"
            f"{self._library.render_agent_brief()}"
        )

    def build_tools(self, context: RuntimeContext) -> list[AgentTool]:
        del context
        primitives = self._backend.public_primitives()
        tools: list[AgentTool] = []

        # 1. Fixed public non-privileged primitives
        for prim_name in sorted(primitives):
            prim_fn = primitives[prim_name]
            tools.append(self._wrap_primitive_tool(prim_name, prim_fn))

        # 2. Dynamically loaded PROMOTED executable skills from the RSI SkillLibraryStore
        atomic_skills, _ = self._library.build_runtime_skill_callables(
            sandbox=self._sandbox,
            primitives=primitives,
            clock=self._clock,
        )
        for entry in self._library.list_promoted_executables():
            skill_obj = atomic_skills[entry.skill_id]
            tools.append(self._wrap_promoted_skill_tool(entry, skill_obj))

        return tools

    def build_input(self, observation: Observation) -> Mapping[str, Any]:
        robot_state = self._backend.public_primitives()["get_robot_state"]()
        return {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Observation seq={observation.sequence}; "
                        f"robot_state={robot_state}. "
                        f"Complete greenhouse task {self._task_spec.task_id!r}."
                    ),
                }
            ]
        }

    def is_complete(
        self,
        context: RuntimeContext,
        agent_result: Mapping[str, Any],
    ) -> bool:
        del context, agent_result
        oracle = self._backend.evaluate_oracle()
        return bool(oracle.get("task_success", False))

    def close(self) -> None:
        errors: list[BaseException] = []
        try:
            self._backend.close()
        except BaseException as exc:
            errors.append(exc)
        try:
            super().close()
        except BaseException as exc:
            errors.append(exc)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("rsi greenhouse task cleanup failed", errors)

    def _wrap_primitive_tool(self, name: str, fn: Any) -> AgentTool:
        def _handler(**kwargs: Any) -> Any:
            out = fn(**kwargs)
            if isinstance(out, Mapping) and out.get("ok") is False:
                raise RecoverableToolError(
                    f"{name} failed ({out.get('detail_code', 'error')}): {out.get('message', '')}"
                )
            return out

        return AgentTool(
            name=name,
            description=f"Fixed greenhouse primitive {name!r}.",
            handler=_handler,
            parameters=_PRIMITIVE_SCHEMAS.get(
                name,
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
        )

    def _wrap_promoted_skill_tool(
        self,
        entry: ExecutableSkillEntry,
        skill: SandboxedCompositeSkill,
    ) -> AgentTool:
        def _handler(**kwargs: Any) -> Mapping[str, Any]:
            self._exec_counter += 1
            res = skill.run(
                SkillExecutionRequest(
                    execution_id=f"{entry.skill_id}-{self._exec_counter}",
                    params=kwargs,
                )
            )
            if not res.success:
                raise RecoverableToolError(
                    f"skill {entry.skill_id!r} failed ({res.detail_code or res.failure_code}): {res.message}"
                )
            return dict(res.output)

        return AgentTool(
            name=entry.skill_id,
            description=f"[Learned Skill v{entry.version}] {entry.description} Trigger: {entry.trigger}",
            handler=_handler,
            parameters=entry.parameters_schema,
        )


_PRIMITIVE_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_task_context": {"type": "object", "properties": {}, "additionalProperties": False},
    "get_robot_state": {"type": "object", "properties": {}, "additionalProperties": False},
    "list_zones": {"type": "object", "properties": {}, "additionalProperties": False},
    "navigate_to_zone": {
        "type": "object",
        "properties": {
            "zone_id": {"type": "string"},
            "bay_index": {"type": "integer"},
        },
        "required": ["zone_id"],
        "additionalProperties": False,
    },
    "scan_zone": {
        "type": "object",
        "properties": {
            "zone_id": {"type": "string"},
            "bay_index": {"type": "integer"},
            "min_ripeness": {"type": "number"},
            "max_results": {"type": "integer"},
        },
        "additionalProperties": False,
    },
    "inspect_cluster": {
        "type": "object",
        "properties": {
            "cluster_id": {"type": "string"},
            "viewpoint": {"type": "string"},
        },
        "required": ["cluster_id"],
        "additionalProperties": False,
    },
    "check_reachability": {
        "type": "object",
        "properties": {
            "tomato_id": {"type": "string"},
            "approach_axis": {"type": "array", "items": {"type": "number"}},
        },
        "required": ["tomato_id"],
        "additionalProperties": False,
    },
    "pick_tomato": {
        "type": "object",
        "properties": {
            "tomato_id": {"type": "string"},
            "approach_axis": {"type": "array", "items": {"type": "number"}},
            "grip_force": {"type": "number"},
        },
        "required": ["tomato_id"],
        "additionalProperties": False,
    },
    "navigate_to_workbench": {"type": "object", "properties": {}, "additionalProperties": False},
    "inspect_workbench": {"type": "object", "properties": {}, "additionalProperties": False},
    "place_in_bin": {
        "type": "object",
        "properties": {"bin_id": {"type": "string"}},
        "required": ["bin_id"],
        "additionalProperties": False,
    },
    "retract_safe": {"type": "object", "properties": {}, "additionalProperties": False},
}


__all__ = ["RsiGreenhouseTask"]
