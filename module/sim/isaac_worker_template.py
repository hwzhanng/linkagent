"""JSON-lines worker entrypoint for IsaacSimBridgeBackend (mock-backed template).

On your Isaac Sim workstation, replace ``_build_backend()`` with an adapter that
wraps your Omniverse / IsaacLab greenhouse stage and sorting workbench while
keeping this exact stdin/stdout JSON-RPC loop intact.
"""

from __future__ import annotations

import base64
import json
import sys
from typing import Any

from proto.greenhouse import GreenhouseTaskSpec
from .mock_greenhouse import MockGreenhouseBackend
from .ports import GreenhouseBackend


def serve_backend_stdio(backend: GreenhouseBackend) -> int:
    """Serve one GreenhouseBackend over newline-delimited JSON on stdin/stdout."""

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "reset":
                spec = GreenhouseTaskSpec.from_dict(req["task_spec"])
                out = backend.reset(spec, int(req["seed"]))
                _write_response({"ok": True, "result": out})
            elif op == "scene_signature":
                _write_response({"ok": True, "result": backend.scene_signature()})
            elif op == "call_primitive":
                prims = backend.public_primitives()
                name = str(req["name"])
                if name not in prims:
                    raise KeyError(f"unknown primitive {name!r}")
                args = req.get("args") or []
                kwargs = req.get("kwargs") or {}
                out = prims[name](*args, **kwargs)
                _write_response({"ok": True, "result": out})
            elif op == "steps_used":
                _write_response({"ok": True, "result": backend.steps_used()})
            elif op == "evaluate_oracle":
                _write_response({"ok": True, "result": dict(backend.evaluate_oracle())})
            elif op == "capture_keyframe":
                img = backend.capture_keyframe(str(req.get("label", "view")))
                b64 = None if img is None else base64.b64encode(img).decode("ascii")
                _write_response({"ok": True, "result_b64": b64})
            elif op == "close":
                backend.close()
                _write_response({"ok": True})
                return 0
            else:
                _write_response({"ok": False, "error": f"unsupported op {op!r}"})
        except Exception as exc:
            _write_response({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    backend.close()
    return 0


def _write_response(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(serve_backend_stdio(MockGreenhouseBackend()))
