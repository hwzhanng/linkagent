"""Restricted Python execution sandbox for RSI skills and CaP task programs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import contextlib
from copy import deepcopy
from dataclasses import dataclass, field
import importlib
import io
from types import MappingProxyType
from typing import Any

from module.skills.core import (
    AtomicSkillBase,
    AtomicSkillDescriptor,
    AtomicSkillFailureCode,
    AtomicSkillResult,
    AtomicSkillStatus,
    Clock,
    SkillTraceEventKind,
    SystemClock,
)
from module.skills.core.contracts import bounded_summary_mapping
from .validator import ALLOWED_IMPORTS, SkillProgramValidator


_MAX_STDOUT_CHARS = 8_192


def _restricted_import(
    name: str,
    globals_: object = None,
    locals_: object = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> object:
    del globals_, locals_
    if level != 0 or fromlist or name not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed in skill sandbox")
    return importlib.import_module(name)


def _safe_builtins(stdout_buf: io.StringIO) -> dict[str, object]:
    def _bounded_write(*args: object, sep: str = " ", end: str = "\n") -> None:
        if stdout_buf.tell() >= _MAX_STDOUT_CHARS:
            return
        chunk = sep.join(str(a) for a in args) + end
        remaining = _MAX_STDOUT_CHARS - stdout_buf.tell()
        stdout_buf.write(chunk[:remaining])

    return {
        "__import__": _restricted_import,
        "Exception": Exception,
        "KeyError": KeyError,
        "RuntimeError": RuntimeError,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "next": next,
        "print": _bounded_write,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }


@dataclass(frozen=True, slots=True)
class PrimitiveCallTrace:
    """One bounded primitive or nested-skill call made inside the sandbox."""

    index: int
    name: str
    kind: str
    ok: bool
    duration_s: float
    inputs_summary: Mapping[str, object] = field(default_factory=dict)
    outputs_summary: Mapping[str, object] = field(default_factory=dict)
    error_type: str | None = None
    error_message: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "kind": self.kind,
            "ok": self.ok,
            "duration_s": self.duration_s,
            "inputs_summary": _thaw_summary(self.inputs_summary),
            "outputs_summary": _thaw_summary(self.outputs_summary),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }


@dataclass(frozen=True, slots=True)
class SandboxExecutionResult:
    """Outcome of running one sandboxed skill function or CaP task program."""

    ok: bool
    output: object | None
    stdout: str
    calls: tuple[PrimitiveCallTrace, ...]
    duration_s: float
    error_type: str | None = None
    error_message: str | None = None
    failure_code: AtomicSkillFailureCode | None = None
    detail_code: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "output": self.output,
            "stdout": self.stdout,
            "calls": [c.as_dict() for c in self.calls],
            "duration_s": self.duration_s,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "failure_code": None if self.failure_code is None else self.failure_code.value,
            "detail_code": self.detail_code,
        }


class SandboxBudgetError(RuntimeError):
    """Raised when sandboxed code exceeds call count or skill recursion budgets."""


class SkillCodeSandbox:
    """Execute validated Python skills or CaP programs over an allowlisted primitive surface."""

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        max_calls: int = 256,
        max_depth: int = 4,
    ) -> None:
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
            raise ValueError("max_calls must be an integer >= 1")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError("max_depth must be an integer >= 1")
        self._clock = SystemClock() if clock is None else clock
        self._max_calls = max_calls
        self._max_depth = max_depth
        self._validator = SkillProgramValidator()

    def execute_program(
        self,
        source: str,
        *,
        primitives: Mapping[str, Callable[..., Any]],
        promoted_skills: Mapping[str, Callable[..., Any]] | None = None,
        extra_context: Mapping[str, Any] | None = None,
    ) -> SandboxExecutionResult:
        """Execute a top-level CaP program expecting an optional ``result`` variable."""

        started_ns = self._clock.monotonic_ns()
        tree, issues = self._validator.validate_source(source)
        errors = [i for i in issues if i.severity == "error"]
        if tree is None or errors:
            msg = "; ".join(f"{e.code}: {e.message}" for e in errors)
            return SandboxExecutionResult(
                ok=False,
                output=None,
                stdout="",
                calls=(),
                duration_s=self._elapsed_s(started_ns),
                error_type="SandboxValidationError",
                error_message=msg,
                failure_code=AtomicSkillFailureCode.SAFETY_REJECTED,
                detail_code=errors[0].code if errors else "sandbox_validation_failed",
            )

        calls: list[PrimitiveCallTrace] = []
        depth_state = {"depth": 0}
        stdout_buf = io.StringIO()
        env = self._build_namespace(
            stdout_buf=stdout_buf,
            primitives=primitives,
            promoted_skills=promoted_skills or {},
            calls=calls,
            depth_state=depth_state,
        )
        if extra_context:
            for key, value in extra_context.items():
                if not isinstance(key, str) or key.startswith("_"):
                    raise ValueError(f"invalid sandbox context key {key!r}")
                env[key] = _detach_value(value)

        try:
            compiled = compile(tree, "<rsi_program>", "exec")
            with contextlib.redirect_stdout(stdout_buf):
                exec(compiled, env, env)  # noqa: S102 - AST-validated restricted sandbox
        except SandboxBudgetError as exc:
            return SandboxExecutionResult(
                ok=False,
                output=None,
                stdout=stdout_buf.getvalue(),
                calls=tuple(calls),
                duration_s=self._elapsed_s(started_ns),
                error_type=type(exc).__name__,
                error_message=str(exc),
                failure_code=AtomicSkillFailureCode.TIMED_OUT,
                detail_code="sandbox_budget_exceeded",
            )
        except Exception as exc:
            return SandboxExecutionResult(
                ok=False,
                output=None,
                stdout=stdout_buf.getvalue(),
                calls=tuple(calls),
                duration_s=self._elapsed_s(started_ns),
                error_type=type(exc).__name__,
                error_message=str(exc),
                failure_code=AtomicSkillFailureCode.COMMAND_FAILED,
                detail_code=_classify_runtime_exception(exc),
            )

        output = _detach_value(env.get("result"))
        return SandboxExecutionResult(
            ok=True,
            output=output,
            stdout=stdout_buf.getvalue(),
            calls=tuple(calls),
            duration_s=self._elapsed_s(started_ns),
        )

    def execute_skill(
        self,
        source: str,
        params: Mapping[str, Any] | None = None,
        *,
        primitives: Mapping[str, Callable[..., Any]],
        promoted_skills: Mapping[str, Callable[..., Any]] | None = None,
        entrypoint: str = "run",
    ) -> SandboxExecutionResult:
        """Execute a validated executable skill function ``def run(**params)``."""

        started_ns = self._clock.monotonic_ns()
        tree, issues = self._validator.validate_source(source)
        errors = [i for i in issues if i.severity == "error"]
        if tree is None or errors:
            msg = "; ".join(f"{e.code}: {e.message}" for e in errors)
            return SandboxExecutionResult(
                ok=False,
                output=None,
                stdout="",
                calls=(),
                duration_s=self._elapsed_s(started_ns),
                error_type="SandboxValidationError",
                error_message=msg,
                failure_code=AtomicSkillFailureCode.SAFETY_REJECTED,
                detail_code=errors[0].code if errors else "sandbox_validation_failed",
            )

        calls: list[PrimitiveCallTrace] = []
        depth_state = {"depth": 0}
        stdout_buf = io.StringIO()
        env = self._build_namespace(
            stdout_buf=stdout_buf,
            primitives=primitives,
            promoted_skills=promoted_skills or {},
            calls=calls,
            depth_state=depth_state,
        )

        try:
            compiled = compile(tree, f"<skill:{entrypoint}>", "exec")
            with contextlib.redirect_stdout(stdout_buf):
                exec(compiled, env, env)  # noqa: S102 - AST-validated restricted sandbox
                fn = env.get(entrypoint)
                if not callable(fn):
                    raise ValueError(
                        f"skill module did not define callable {entrypoint!r}"
                    )
                safe_params = {
                    str(k): _detach_value(v) for k, v in (params or {}).items()
                }
                raw_output = fn(**safe_params)
        except SandboxBudgetError as exc:
            return SandboxExecutionResult(
                ok=False,
                output=None,
                stdout=stdout_buf.getvalue(),
                calls=tuple(calls),
                duration_s=self._elapsed_s(started_ns),
                error_type=type(exc).__name__,
                error_message=str(exc),
                failure_code=AtomicSkillFailureCode.TIMED_OUT,
                detail_code="sandbox_budget_exceeded",
            )
        except Exception as exc:
            return SandboxExecutionResult(
                ok=False,
                output=None,
                stdout=stdout_buf.getvalue(),
                calls=tuple(calls),
                duration_s=self._elapsed_s(started_ns),
                error_type=type(exc).__name__,
                error_message=str(exc),
                failure_code=AtomicSkillFailureCode.COMMAND_FAILED,
                detail_code=_classify_runtime_exception(exc),
            )

        return SandboxExecutionResult(
            ok=True,
            output=_detach_value(raw_output),
            stdout=stdout_buf.getvalue(),
            calls=tuple(calls),
            duration_s=self._elapsed_s(started_ns),
        )

    def _build_namespace(
        self,
        *,
        stdout_buf: io.StringIO,
        primitives: Mapping[str, Callable[..., Any]],
        promoted_skills: Mapping[str, Callable[..., Any]],
        calls: list[PrimitiveCallTrace],
        depth_state: dict[str, int],
    ) -> dict[str, Any]:
        env: dict[str, Any] = {"__builtins__": _safe_builtins(stdout_buf)}
        for name, fn in primitives.items():
            env[name] = self._wrap_callable(
                name,
                fn,
                kind="primitive",
                calls=calls,
                depth_state=depth_state,
            )
        for name, fn in promoted_skills.items():
            if name in env:
                continue
            env[name] = self._wrap_callable(
                name,
                fn,
                kind="skill",
                calls=calls,
                depth_state=depth_state,
            )
        return env

    def _wrap_callable(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        kind: str,
        calls: list[PrimitiveCallTrace],
        depth_state: dict[str, int],
    ) -> Callable[..., Any]:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if len(calls) >= self._max_calls:
                raise SandboxBudgetError(
                    f"exceeded max sandbox calls ({self._max_calls}) at {name!r}"
                )
            if depth_state["depth"] >= self._max_depth:
                raise SandboxBudgetError(
                    f"exceeded max skill call depth ({self._max_depth}) at {name!r}"
                )
            t0 = self._clock.monotonic_ns()
            depth_state["depth"] += 1
            inputs_summary = bounded_summary_mapping(
                {"args": args, "kwargs": kwargs}
            )
            try:
                raw_out = fn(*args, **kwargs)
            except Exception as exc:
                calls.append(
                    PrimitiveCallTrace(
                        index=len(calls),
                        name=name,
                        kind=kind,
                        ok=False,
                        duration_s=self._elapsed_s(t0),
                        inputs_summary=inputs_summary,
                        error_type=type(exc).__name__,
                        error_message=str(exc)[:256],
                    )
                )
                raise
            finally:
                depth_state["depth"] -= 1

            detached = _detach_value(raw_out)
            out_ok = True
            if isinstance(detached, Mapping) and detached.get("ok") is False:
                out_ok = False
            calls.append(
                PrimitiveCallTrace(
                    index=len(calls),
                    name=name,
                    kind=kind,
                    ok=out_ok,
                    duration_s=self._elapsed_s(t0),
                    inputs_summary=inputs_summary,
                    outputs_summary=bounded_summary_mapping(
                        detached if isinstance(detached, Mapping) else {"value": detached}
                    ),
                )
            )
            return detached

        return _wrapped

    def _elapsed_s(self, started_ns: int) -> float:
        return max(0.0, (self._clock.monotonic_ns() - started_ns) / 1_000_000_000.0)


@dataclass(frozen=True, slots=True)
class SkillExecutionRequest:
    execution_id: str
    params: Mapping[str, Any] = field(default_factory=dict)


class SandboxedCompositeSkill(AtomicSkillBase):
    """Wrap one validated executable skill code string as a first-class AtomicSkill."""

    def __init__(
        self,
        *,
        descriptor: AtomicSkillDescriptor,
        source: str,
        sandbox: SkillCodeSandbox,
        primitives: Mapping[str, Callable[..., Any]],
        promoted_skills: Mapping[str, Callable[..., Any]] | None = None,
        clock: Clock | None = None,
    ) -> None:
        super().__init__(clock=clock)
        self.descriptor = descriptor
        self._source = source
        self._sandbox = sandbox
        self._primitives = MappingProxyType(dict(primitives))
        self._promoted_skills = MappingProxyType(dict(promoted_skills or {}))

    def run(self, request: object) -> AtomicSkillResult:
        execution_id = self._execution_id(request)
        cached = self._cached(execution_id)
        if cached is not None:
            return cached
        params = getattr(request, "params", {})
        if not isinstance(params, Mapping):
            raise TypeError("request.params must be a mapping")
        recorder = self._recorder(execution_id)
        recorder.record(
            "execute",
            SkillTraceEventKind.STARTED,
            input_summary=dict(params),
        )
        res = self._sandbox.execute_skill(
            self._source,
            params=params,
            primitives=self._primitives,
            promoted_skills=self._promoted_skills,
        )
        for call in res.calls:
            recorder.record(
                call.name,
                SkillTraceEventKind.CHECKPOINT,
                message="" if call.ok else (call.error_message or "call_failed"),
                input_summary=call.inputs_summary,
                output_summary=call.outputs_summary,
            )
        if not res.ok:
            recorder.record(
                "execute",
                SkillTraceEventKind.FAILED,
                message=res.error_message or "skill execution failed",
            )
            return self._result(
                recorder,
                status=AtomicSkillStatus.RETRYABLE_FAILURE,
                failure_code=res.failure_code or AtomicSkillFailureCode.COMMAND_FAILED,
                detail_code=res.detail_code or "skill_runtime_error",
                message=res.error_message or "skill execution failed",
                output={"stdout": res.stdout},
            )
        output_map = (
            dict(res.output)
            if isinstance(res.output, Mapping)
            else {"value": res.output}
        )
        if output_map.get("ok") is False:
            detail = str(output_map.get("detail_code") or "skill_reported_failure")
            msg = str(output_map.get("message") or "skill returned ok=False")
            recorder.record("execute", SkillTraceEventKind.FAILED, message=msg)
            return self._result(
                recorder,
                status=AtomicSkillStatus.RETRYABLE_FAILURE,
                failure_code=AtomicSkillFailureCode.VERIFICATION_FAILED,
                detail_code=detail,
                message=msg,
                output=output_map,
            )
        recorder.record(
            "execute",
            SkillTraceEventKind.SUCCEEDED,
            output_summary=output_map,
        )
        return self._result(
            recorder,
            status=AtomicSkillStatus.SUCCEEDED,
            message="ok",
            output=output_map,
        )


def _thaw_summary(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _thaw_summary(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_summary(v) for v in value]
    return value


def _detach_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _detach_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_detach_value(v) for v in value]
    return deepcopy(value)


def _classify_runtime_exception(exc: Exception) -> str:
    text = str(exc).lower()
    if "not defined" in text or isinstance(exc, NameError):
        return "undefined_name"
    if isinstance(exc, KeyError):
        return "missing_key"
    if isinstance(exc, TypeError):
        return "type_error"
    if isinstance(exc, ValueError):
        return "value_error"
    return type(exc).__name__.lower()


__all__ = [
    "PrimitiveCallTrace",
    "SandboxBudgetError",
    "SandboxExecutionResult",
    "SandboxedCompositeSkill",
    "SkillCodeSandbox",
    "SkillExecutionRequest",
]
