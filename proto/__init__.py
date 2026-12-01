"""Public, lazily loaded backend-neutral DTO contract."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "Action",
    "GraspCandidate",
    "Observation",
    "Pose",
    "Result",
    "VisionInstance",
    "VisionResult",
]


_EXPORTS = {
    "Action": ("proto._base_proto", "Action"),
    "GraspCandidate": ("proto.manipulation", "GraspCandidate"),
    "Observation": ("proto._base_proto", "Observation"),
    "Pose": ("proto.manipulation", "Pose"),
    "Result": ("proto._base_proto", "Result"),
    "VisionInstance": ("proto.perception", "VisionInstance"),
    "VisionResult": ("proto.perception", "VisionResult"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
