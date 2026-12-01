"""SDK-neutral subprocess/JSON-RPC bridge for running Isaac Sim on a GPU workstation.

Implements ASPIRE's Isaac Sim operational safeguards:
- Zero ``omni`` / ``isaaclab`` / ``torch`` imports in core ``module/``.
- ``fresh_process_per_episode=True`` default so PhysX/Omniverse state never leaks.
- Dedicated process group (``start_new_session=True``) + hard ``request_timeout_s``
  via ``selectors`` so hung Isaac Sim workers are killed cleanly with ``os.killpg``
  and never orphan GPU VRAM.
- Tolerates known Isaac Sim shutdown exit code 139 (-11/SIGSEGV) after ``close``
  acknowledgement, judging episodes strictly by RPC outcome rather than teardown code.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
import json
import os
import selectors
import signal
import subprocess
import time
from typing import Any

from proto.greenhouse import GreenhouseTaskSpec
from .ports import PUBLIC_PRIMITIVE_NAMES


class IsaacBridgeError(RuntimeError):
    """Raised when the isolated Isaac Sim worker process fails or violates protocol."""


class IsaacBridgeTimeoutError(IsaacBridgeError):
    """Raised when an Isaac Sim worker hangs past ``request_timeout_s`` and is killed."""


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
        if isinstance(request_timeout_s, bool) or not isinstance(
            request_timeout_s, (int, float)
        ) or float(request_timeout_s) <= 0.0:
            raise ValueError("request_timeout_s must be > 0")
        self._worker_command = tuple(worker_command)
        self._cwd = cwd
        self._fresh_process_per_episode = bool(fresh_process_per_episode)
        self._request_timeout_s = float(request_timeout_s)
        self._proc: subprocess.Popen[bytes] | None = None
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
        return {
            name: self._make_primitive_proxy(name)
            for name in sorted(PUBLIC_PRIMITIVE_NAMES)
        }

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
            start_new_session=True,
        )

    def _kill_process_group(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        except Exception:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _stop_worker(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write((json.dumps({"op": "close"}) + "\n").encode("utf-8"))
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
                try:
                    # Wait briefly for graceful teardown (exit 0 or known Isaac SIGSEGV 139/-11)
                    proc.wait(timeout=min(5.0, self._request_timeout_s))
                except subprocess.TimeoutExpired:
                    self._kill_process_group(proc)
        except Exception:
            self._kill_process_group(proc)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def _readline_with_timeout(self, proc: subprocess.Popen[bytes]) -> bytes:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        buf = bytearray()
        deadline = time.monotonic() + self._request_timeout_s
        selector = selectors.DefaultSelector()
        try:
            selector.register(fd, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._kill_process_group(proc)
                    self._proc = None
                    raise IsaacBridgeTimeoutError(
                        f"Isaac Sim worker timed out after {self._request_timeout_s:.2f}s "
                        "and its process group was killed to prevent GPU VRAM leak"
                    )
                events = selector.select(timeout=min(0.25, remaining))
                if not events:
                    if proc.poll() is not None and not buf:
                        return b""
                    continue
                chunk = os.read(fd, 1)
                if not chunk:
                    return bytes(buf)
                buf.extend(chunk)
                if chunk == b"\n":
                    return bytes(buf)
        finally:
            selector.close()

    def _rpc(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise IsaacBridgeError("Isaac Sim worker process is not running")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        line = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            raise IsaacBridgeError("Isaac Sim worker closed stdin unexpectedly") from exc

        raw_bytes = self._readline_with_timeout(self._proc)
        raw = raw_bytes.decode("utf-8", errors="replace").strip()
        if not raw:
            err = ""
            if self._proc is not None and self._proc.stderr is not None:
                try:
                    err = self._proc.stderr.read(512).decode("utf-8", errors="replace")
                except Exception:
                    err = ""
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


__all__ = ["IsaacBridgeError", "IsaacBridgeTimeoutError", "IsaacSimBridgeBackend"]
