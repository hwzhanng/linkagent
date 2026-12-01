"""SDK-neutral subprocess/JSON-RPC bridge for running Isaac Sim on a GPU workstation.

Keeps ``module/`` 100% free of ``omni`` / ``isaaclab`` / ``torch`` imports while
implementing ASPIRE's Isaac Sim best practice: optional fresh worker process per
episode so PhysX and Omniverse state never leak across seeds.

Worker JSON-lines protocol (stdin -> stdout, one JSON object per line):
  Request:  {"op": "reset", "task_spec": {...}, "seed": 51}
  Response: {"ok": true, "result": {...}}
  Request:  {"op": "scene_signature"}
  Response: {"ok": true, "result": "<sha256-prefix>"}
  Request:  {"op": "call_primitive", "name": "scan_zone", "args": [], "kwargs": {...}}
  Response: {"ok": true, "result": {...}}
  Request:  {"op": "steps_used"}
  Response: {"ok": true, "result": 42}
  Request:  {"op": "evaluate_oracle"}
  Response: {"ok": true, "result": {"task_success": true, ...}}
  Request:  {"op": "capture_keyframe", "label": "before_pick"}
  Response: {"ok": true, "result_b64": "<base64-png-or-null>"}
  Request:  {"op": "close"}
  Response: {"ok": true}
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
import json
import subprocess
from typing import Any

from proto.greenhouse import GreenhouseTaskSpec
from .ports import PUBLIC_PRIMITIVE_NAMES


class IsaacBridgeError(RuntimeError):
    """Raised when the isolated Isaac Sim worker process fails or violates protocol."""


class IsaacSimBridgeBackend:
    """Isolated subprocess JSON-RPC client implementing ``GreenhouseBackend``."""

    def __init__(
        self,
        worker_command: Sequence[str],
        *,
        cwd: str | None = None,
        fresh_process_per_episode: bool = True,
        request_timeout_s: float = 120.0,
    ) -> None:
        if not worker_command or not all(isinstance(arg, str) and arg for arg in worker_command):
            raise ValueError("worker_command must be a non-empty sequence of strings")
        self._worker_command = tuple(worker_command)
        self._cwd = cwd
        self._fresh_process_per_episode = bool(fresh_process_per_episode)
        self._request_timeout_s = float(request_timeout_s)
        self._proc: subprocess.Popen[str] | None = None
        self._closed = False

    def reset(self, task_spec: GreenhouseTaskSpec, seed: int) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("IsaacSimBridgeBackend is closed")
        if self._fresh_process_per_episode:
            self._stop_worker()
        self._ensure_worker()
        resp = self._rpc(
            {
                "op": "reset",
                "task_spec": task_spec.as_dict(),
                "seed": int(seed),
            }
        )
        result = resp.get("result")
        if not isinstance(result, Mapping):
            raise IsaacBridgeError("Isaac worker reset must return a mapping result")
        return dict(result)

    def scene_signature(self) -> str:
        resp = self._rpc({"op": "scene_signature"})
        return str(resp.get("result", ""))

    def public_primitives(self) -> Mapping[str, Callable[..., Any]]:
        primitives: dict[str, Callable[..., Any]] = {}
        for name in sorted(PUBLIC_PRIMITIVE_NAMES):
            primitives[name] = self._make_primitive_proxy(name)
        return primitives

    def steps_used(self) -> int:
        resp = self._rpc({"op": "steps_used"})
        return int(resp.get("result", 0))

    def evaluate_oracle(self) -> Mapping[str, Any]:
        resp = self._rpc({"op": "evaluate_oracle"})
        result = resp.get("result")
        if not isinstance(result, Mapping):
            raise IsaacBridgeError("Isaac worker evaluate_oracle must return a mapping")
        return dict(result)

    def capture_keyframe(self, label: str = "view") -> bytes | None:
        resp = self._rpc({"op": "capture_keyframe", "label": label})
        b64 = resp.get("result_b64")
        if not isinstance(b64, str) or not b64:
            return None
        return base64.b64decode(b64.encode("ascii"))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_worker()

    def _make_primitive_proxy(self, name: str) -> Callable[..., Any]:
        def _proxy(*args: Any, **kwargs: Any) -> Any:
            resp = self._rpc(
                {
                    "op": "call_primitive",
                    "name": name,
                    "args": list(args),
                    "kwargs": dict(kwargs),
                }
            )
            return resp.get("result")

        return _proxy

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            self._worker_command,
            cwd=self._cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _stop_worker(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"op": "close"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5.0)
        except Exception:
            proc.kill()
            proc.wait(timeout=5.0)
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    def _rpc(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise IsaacBridgeError("Isaac Sim worker process is not running")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        line = json.dumps(request, ensure_ascii=False)
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read()[:512]
            raise IsaacBridgeError(f"Isaac Sim worker exited unexpectedly: {err}")
        try:
            resp = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise IsaacBridgeError(f"invalid JSON from Isaac worker: {raw[:200]!r}") from exc
        if not isinstance(resp, Mapping) or not resp.get("ok"):
            raise IsaacBridgeError(
                f"Isaac worker error for {request.get('op')}: {resp.get('error', resp)}"
            )
        return resp


__all__ = ["IsaacBridgeError", "IsaacSimBridgeBackend"]
