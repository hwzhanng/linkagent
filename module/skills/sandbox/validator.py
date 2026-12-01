"""AST static safety, non-privileged API, and defect validator for RSI skills."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable, Literal


ALLOWED_IMPORTS = frozenset({"math"})

SAFE_BUILTIN_NAMES = frozenset(
    {
        "Exception",
        "KeyError",
        "RuntimeError",
        "TypeError",
        "ValueError",
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "float",
        "int",
        "len",
        "list",
        "max",
        "min",
        "next",
        "print",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    }
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "hasattr",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

PRIVILEGED_IDENTIFIERS = frozenset(
    {
        "ground_truth",
        "groundtruth",
        "isaacsim",
        "mujoco",
        "native_env",
        "omni",
        "oracle",
        "privileged",
        "qpos",
        "qvel",
        "raw_observation",
        "raw_state",
        "reward",
        "sim_state",
        "task_success",
    }
)


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    severity: Literal["error", "warning"]
    code: str
    message: str
    line: int | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "line": self.line,
        }


class SkillProgramValidator(ast.NodeVisitor):
    """Validate generated skill or policy code before execution or promotion."""

    _FORBIDDEN_NODES = (
        ast.AsyncFor,
        ast.AsyncFunctionDef,
        ast.AsyncWith,
        ast.Await,
        ast.ClassDef,
        ast.Delete,
        ast.Global,
        ast.ImportFrom,
        ast.Nonlocal,
        ast.With,
    )

    def __init__(self) -> None:
        self.issues: list[ValidationIssue] = []

    def validate_source(self, source: str) -> tuple[ast.Module | None, list[ValidationIssue]]:
        self.issues = []
        if not isinstance(source, str) or not source.strip():
            self.issues.append(
                ValidationIssue("error", "empty_source", "skill source must be non-empty")
            )
            return None, list(self.issues)
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            self.issues.append(
                ValidationIssue(
                    "error",
                    "syntax_error",
                    f"syntax error: {exc.msg}",
                    line=exc.lineno,
                )
            )
            return None, list(self.issues)

        self.visit(tree)
        return tree, list(self.issues)

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, self._FORBIDDEN_NODES):
            self.issues.append(
                ValidationIssue(
                    "error",
                    "forbidden_syntax",
                    f"{type(node).__name__} is not allowed in sandboxed skill code",
                    line=getattr(node, "lineno", None),
                )
            )
            return
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS or alias.asname is not None:
                self.issues.append(
                    ValidationIssue(
                        "error",
                        "forbidden_import",
                        f"import {alias.name!r} is forbidden; only {sorted(ALLOWED_IMPORTS)} allowed without alias",
                        line=node.lineno,
                    )
                )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_"):
            self.issues.append(
                ValidationIssue(
                    "error",
                    "dunder_or_private_name",
                    f"private or dunder identifier {node.id!r} is forbidden",
                    line=node.lineno,
                )
            )
        if node.id in FORBIDDEN_CALL_NAMES:
            self.issues.append(
                ValidationIssue(
                    "error",
                    "forbidden_builtin",
                    f"builtin {node.id!r} is forbidden in sandboxed skill code",
                    line=node.lineno,
                )
            )
        if node.id.lower() in PRIVILEGED_IDENTIFIERS:
            self.issues.append(
                ValidationIssue(
                    "error",
                    "privileged_identifier",
                    f"privileged identifier {node.id!r} is forbidden in policy/skill code",
                    line=node.lineno,
                )
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self.issues.append(
                ValidationIssue(
                    "error",
                    "dunder_or_private_attr",
                    f"private or dunder attribute '.{node.attr}' is forbidden",
                    line=node.lineno,
                )
            )
        if node.attr.lower() in PRIVILEGED_IDENTIFIERS:
            self.issues.append(
                ValidationIssue(
                    "error",
                    "privileged_attribute",
                    f"privileged attribute '.{node.attr}' is forbidden",
                    line=node.lineno,
                )
            )
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            key = node.slice.value.lower()
            if key in PRIVILEGED_IDENTIFIERS:
                self.issues.append(
                    ValidationIssue(
                        "error",
                        "privileged_key_access",
                        f"accessing privileged key {node.slice.value!r} is forbidden",
                        line=node.lineno,
                    )
                )
        self.generic_visit(node)


def find_undefined_names(
    tree: ast.Module,
    *,
    allowed_names: Iterable[str],
) -> list[ValidationIssue]:
    """Return errors for free variable reads not defined locally or in allowed_names."""

    base_scope = set(SAFE_BUILTIN_NAMES) | set(allowed_names)
    issues: list[ValidationIssue] = []

    def collect_targets(target: ast.AST, dest: set[str]) -> None:
        if isinstance(target, ast.Name):
            dest.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                collect_targets(elt, dest)
        elif isinstance(target, ast.Starred):
            collect_targets(target.value, dest)

    def predeclare_block(stmts: list[ast.stmt], scope: set[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.FunctionDef):
                scope.add(stmt.name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    scope.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    collect_targets(t, scope)
            elif isinstance(stmt, ast.AnnAssign):
                collect_targets(stmt.target, scope)
            elif isinstance(stmt, ast.For):
                collect_targets(stmt.target, scope)
                predeclare_block(stmt.body, scope)
                predeclare_block(stmt.orelse, scope)
            elif isinstance(stmt, (ast.If, ast.While)):
                predeclare_block(stmt.body, scope)
                predeclare_block(stmt.orelse, scope)
            elif isinstance(stmt, ast.Try):
                predeclare_block(stmt.body, scope)
                for handler in stmt.handlers:
                    if handler.name:
                        scope.add(handler.name)
                    predeclare_block(handler.body, scope)
                predeclare_block(stmt.orelse, scope)
                predeclare_block(stmt.finalbody, scope)

    def check_expr(node: ast.AST, scope: set[str]) -> None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in scope:
                issues.append(
                    ValidationIssue(
                        "error",
                        "undefined_name",
                        f"name {node.id!r} is not defined in skill scope or allowed primitives",
                        line=node.lineno,
                    )
                )
            return
        if isinstance(node, ast.Lambda):
            inner = set(scope)
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                inner.add(arg.arg)
            if node.args.vararg:
                inner.add(node.args.vararg.arg)
            if node.args.kwarg:
                inner.add(node.args.kwarg.arg)
            for default in node.args.defaults:
                check_expr(default, scope)
            for default in node.args.kw_defaults:
                if default is not None:
                    check_expr(default, scope)
            check_expr(node.body, inner)
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            comp_scope = set(scope)
            for gen in node.generators:
                check_expr(gen.iter, comp_scope)
                collect_targets(gen.target, comp_scope)
                for cond in gen.ifs:
                    check_expr(cond, comp_scope)
            if isinstance(node, ast.DictComp):
                check_expr(node.key, comp_scope)
                check_expr(node.value, comp_scope)
            else:
                check_expr(node.elt, comp_scope)
            return
        if isinstance(node, ast.NamedExpr):
            check_expr(node.value, scope)
            collect_targets(node.target, scope)
            return
        for child in ast.iter_child_nodes(node):
            check_expr(child, scope)

    def check_block(stmts: list[ast.stmt], parent_scope: set[str]) -> None:
        scope = set(parent_scope)
        predeclare_block(stmts, scope)
        for stmt in stmts:
            if isinstance(stmt, ast.FunctionDef):
                fn_scope = set(scope)
                for arg in (
                    list(stmt.args.posonlyargs)
                    + list(stmt.args.args)
                    + list(stmt.args.kwonlyargs)
                ):
                    fn_scope.add(arg.arg)
                if stmt.args.vararg:
                    fn_scope.add(stmt.args.vararg.arg)
                if stmt.args.kwarg:
                    fn_scope.add(stmt.args.kwarg.arg)
                for default in stmt.args.defaults:
                    check_expr(default, scope)
                for default in stmt.args.kw_defaults:
                    if default is not None:
                        check_expr(default, scope)
                check_block(stmt.body, fn_scope)
            elif isinstance(stmt, ast.For):
                check_expr(stmt.iter, scope)
                check_block(stmt.body, scope)
                check_block(stmt.orelse, scope)
            elif isinstance(stmt, (ast.If, ast.While)):
                check_expr(stmt.test, scope)
                check_block(stmt.body, scope)
                check_block(stmt.orelse, scope)
            elif isinstance(stmt, ast.Try):
                check_block(stmt.body, scope)
                for handler in stmt.handlers:
                    if handler.type is not None:
                        check_expr(handler.type, scope)
                    check_block(handler.body, scope)
                check_block(stmt.orelse, scope)
                check_block(stmt.finalbody, scope)
            else:
                for child in ast.iter_child_nodes(stmt):
                    check_expr(child, scope)

    check_block(tree.body, base_scope)
    return issues


def detect_seeded_search_bugs(tree: ast.Module) -> list[ValidationIssue]:
    """Detect ASPIRE-style unguarded search bugs (seeded fallback or empty min/max)."""

    issues: list[ValidationIssue] = []

    def scan_body(stmts: list[ast.stmt]) -> None:
        seeded_non_none: dict[str, int] = {}
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.FunctionDef):
                scan_body(stmt.body)
                continue
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                var = stmt.targets[0].id
                is_none = isinstance(stmt.value, ast.Constant) and stmt.value.value is None
                if not is_none and any(
                    token in var.lower()
                    for token in ("best", "chosen", "selected", "candidate", "pose", "quat")
                ):
                    seeded_non_none[var] = stmt.lineno
            elif isinstance(stmt, ast.For):
                assigned_in_if: set[str] = set()
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.If):
                        for inner in ast.walk(sub):
                            if (
                                isinstance(inner, ast.Assign)
                                and len(inner.targets) == 1
                                and isinstance(inner.targets[0], ast.Name)
                            ):
                                assigned_in_if.add(inner.targets[0].id)
                risky = assigned_in_if & set(seeded_non_none)
                if risky:
                    # Check whether a later statement guards a matched flag
                    tail_names = {
                        n.id
                        for later in stmts[idx + 1 :]
                        for n in ast.walk(later)
                        if isinstance(n, ast.Name)
                    }
                    has_flag = any(
                        tok in name.lower()
                        for name in tail_names
                        for tok in ("found", "matched", "valid", "ok")
                    )
                    if not has_flag:
                        for var in sorted(risky):
                            issues.append(
                                ValidationIssue(
                                    "error",
                                    "seeded_search_no_empty_case",
                                    f"search variable {var!r} is seeded with a non-None value "
                                    f"(line {seeded_non_none[var]}) before conditional loop update "
                                    "without a matched/found guard",
                                    line=stmt.lineno,
                                )
                            )
                scan_body(stmt.body)
            elif isinstance(stmt, (ast.If, ast.While)):
                scan_body(stmt.body)
                scan_body(stmt.orelse)

        # Also check unguarded min()/max() over a single variable without default=
        for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"min", "max"}
                and len(node.args) == 1
                and not any(kw.arg == "default" for kw in node.keywords)
            ):
                arg = node.args[0]
                if isinstance(arg, (ast.ListComp, ast.GeneratorExp)):
                    issues.append(
                        ValidationIssue(
                            "warning",
                            "unguarded_min_max_comprehension",
                            f"{node.func.id}() over a comprehension without default= may raise ValueError on empty input",
                            line=node.lineno,
                        )
                    )

    scan_body(tree.body)
    return issues


def extract_entrypoint_signature(
    tree: ast.Module,
    *,
    func_name: str = "run",
) -> tuple[tuple[str, ...], tuple[str, ...], list[ValidationIssue]]:
    """Extract ``(all_params, required_params, issues)`` for ``def run(...)``."""

    issues: list[ValidationIssue] = []
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == func_name
    ]
    if not matches:
        issues.append(
            ValidationIssue(
                "error",
                "missing_entrypoint",
                f"executable skill must define top-level function {func_name!r}",
            )
        )
        return (), (), issues
    fn = matches[-1]
    if fn.args.posonlyargs or fn.args.vararg or fn.args.kwarg:
        issues.append(
            ValidationIssue(
                "error",
                "unsupported_entrypoint_signature",
                f"{func_name}() cannot use positional-only, *args, or **kwargs",
                line=fn.lineno,
            )
        )
        return (), (), issues

    pos_args = [a.arg for a in fn.args.args]
    num_pos_defaults = len(fn.args.defaults)
    required_pos = pos_args[: len(pos_args) - num_pos_defaults]

    kw_args = [a.arg for a in fn.args.kwonlyargs]
    required_kw = [
        name
        for name, default in zip(kw_args, fn.args.kw_defaults)
        if default is None
    ]
    all_params = tuple(pos_args + kw_args)
    required_params = tuple(required_pos + required_kw)
    return all_params, required_params, issues


__all__ = [
    "ALLOWED_IMPORTS",
    "FORBIDDEN_CALL_NAMES",
    "PRIVILEGED_IDENTIFIERS",
    "SAFE_BUILTIN_NAMES",
    "SkillProgramValidator",
    "ValidationIssue",
    "detect_seeded_search_bugs",
    "extract_entrypoint_signature",
    "find_undefined_names",
]
