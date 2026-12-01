"""Host-only simulation backend protocol and fixed public primitive surface."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

from proto.greenhouse import GreenhouseTaskSpec


PUBLIC_PRIMITIVE_NAMES: frozenset[str] = frozenset(
    {
        "get_task_context",
        "get_robot_state",
        "list_zones",
        "navigate_to_zone",
        "scan_zone",
        "inspect_cluster",
        "check_reachability",
        "pick_tomato",
        "navigate_to_workbench",
        "inspect_workbench",
        "place_in_bin",
        "retract_safe",
    }
)


@runtime_checkable
class GreenhouseBackend(Protocol):
    """Host-owned simulation backend; NEVER injected directly into skill sandboxes.

    Implemented both by ``MockGreenhouseBackend`` (fast deterministic 1,200-tomato
    greenhouse on local Mac/CI) and ``IsaacSimBridgeBackend`` (subprocess/RPC worker
    connecting to Isaac Sim on the GPU workstation).
    """

    def reset(self, task_spec: GreenhouseTaskSpec, seed: int) -> dict[str, Any]:
        """Reset simulation to ``(task_spec, seed)`` and return non-privileged initial summary."""

    def scene_signature(self) -> str:
        """Return deterministic hash of the seeded world layout (host-only seeding audit)."""

    def public_primitives(self) -> Mapping[str, Callable[..., Any]]:
        """Return the exact non-privileged public primitive map exposed to skills/agents."""

    def steps_used(self) -> int:
        """Return simulation control steps/ticks consumed in the current episode."""

    def evaluate_oracle(self) -> Mapping[str, Any]:
        """Host-only ground-truth oracle evaluation (never exposed to skill code)."""

    def capture_keyframe(self, label: str = "view") -> bytes | None:
        """Capture an optional RGB PNG keyframe for RunArtifact diagnostics."""

    def close(self) -> None:
        """Idempotently release backend resources."""


__all__ = ["GreenhouseBackend", "PUBLIC_PRIMITIVE_NAMES"]
