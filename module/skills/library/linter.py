"""Static Skill Library Linter modeled after ASPIRE's lint_skills.py."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re

from module.skills.sandbox.validator import (
    SkillProgramValidator,
    ValidationIssue,
    detect_seeded_search_bugs,
    extract_entrypoint_signature,
    find_undefined_names,
)
from .models import ExecutableSkillEntry, PlaybookEntry


_MAX_PROSE_WORDS = 400
_SEED_LEAK_PATTERN = re.compile(r"\bseed[s]?\s*#?\d+(?:\s*,\s*\d+)*\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class LintReport:
    passed: bool
    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "errors": [e.as_dict() for e in self.errors],
            "warnings": [w.as_dict() for w in self.warnings],
        }


class SkillLinter:
    """Enforce sandbox validity, symbol hygiene, DAG acyclicity, and anti-bloat rules."""

    def __init__(self, *, allowed_primitives: Iterable[str]) -> None:
        self._allowed_primitives = frozenset(allowed_primitives)
        self._validator = SkillProgramValidator()

    def lint_executable_skill(
        self,
        entry: ExecutableSkillEntry,
        *,
        promoted_skill_ids: Iterable[str] = (),
        dependency_graph: Mapping[str, Iterable[str]] | None = None,
    ) -> LintReport:
        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []
        promoted_set = set(promoted_skill_ids)

        # 1. Dependency existence & DAG cycle check
        missing_deps = [d for d in entry.depends_on_skills if d not in promoted_set]
        for dep in missing_deps:
            errors.append(
                ValidationIssue(
                    "error",
                    "missing_skill_dependency",
                    f"depends on unpromoted or unknown skill {dep!r}",
                )
            )
        if dependency_graph is not None:
            graph = {k: tuple(v) for k, v in dependency_graph.items()}
            graph[entry.skill_id] = entry.depends_on_skills
            cycle = _find_cycle(graph, start=entry.skill_id)
            if cycle:
                errors.append(
                    ValidationIssue(
                        "error",
                        "skill_dependency_cycle",
                        f"cyclic skill dependency detected: {' -> '.join(cycle)}",
                    )
                )

        # 2. AST sandbox validation + symbol resolution + entrypoint signature check
        tree, issues = self._validator.validate_source(entry.code)
        _partition_issues(issues, errors, warnings)
        allowed_symbols = set(self._allowed_primitives) | set(entry.depends_on_skills)

        if tree is not None:
            all_params, required_params, sig_issues = extract_entrypoint_signature(
                tree, func_name="run"
            )
            _partition_issues(sig_issues, errors, warnings)

            # Check parameters_schema agrees with def run(...)
            schema = entry.parameters_schema
            if not isinstance(schema, Mapping) or schema.get("type") != "object":
                errors.append(
                    ValidationIssue(
                        "error",
                        "invalid_parameters_schema",
                        "parameters_schema must be an object JSON schema",
                    )
                )
            else:
                props = schema.get("properties", {})
                req = schema.get("required", [])
                if not isinstance(props, Mapping):
                    errors.append(
                        ValidationIssue(
                            "error",
                            "invalid_parameters_schema",
                            "parameters_schema.properties must be a mapping",
                        )
                    )
                else:
                    schema_keys = set(props.keys())
                    fn_keys = set(all_params)
                    extra_in_schema = schema_keys - fn_keys
                    missing_in_schema = set(required_params) - schema_keys
                    if extra_in_schema:
                        errors.append(
                            ValidationIssue(
                                "error",
                                "schema_signature_mismatch",
                                f"parameters_schema declares unknown params: {sorted(extra_in_schema)}",
                            )
                        )
                    if missing_in_schema:
                        errors.append(
                            ValidationIssue(
                                "error",
                                "schema_signature_mismatch",
                                f"required run() params missing from parameters_schema: {sorted(missing_in_schema)}",
                            )
                        )
                    if isinstance(req, list) and not set(required_params).issubset(set(req)):
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                "schema_required_incomplete",
                                "parameters_schema.required omits required run() parameters",
                            )
                        )

            undef = find_undefined_names(tree, allowed_names=allowed_symbols)
            _partition_issues(undef, errors, warnings)

            search_issues = detect_seeded_search_bugs(tree)
            _partition_issues(search_issues, errors, warnings)

            _check_loop_budget_advisory(tree, entry.code, warnings)

        # 3. Precondition snippet validation (if present)
        if entry.precondition_code.strip():
            ptree, pissues = self._validator.validate_source(entry.precondition_code)
            _partition_issues(pissues, errors, warnings)
            if ptree is not None:
                pundef = find_undefined_names(
                    ptree,
                    allowed_names=allowed_symbols | set(entry.parameters_schema.get("properties", {}).keys()),
                )
                _partition_issues(pundef, errors, warnings)

        # 4. Seed-leakage & bloat advisories
        for text_label, text in (
            ("description", entry.description),
            ("trigger", entry.trigger),
            ("evidence", " ".join(entry.evidence)),
        ):
            if _SEED_LEAK_PATTERN.search(text):
                warnings.append(
                    ValidationIssue(
                        "warning",
                        "seed_id_in_skill_text",
                        f"{text_label} references specific seed IDs; prefer aggregate pass rates",
                    )
                )

        word_count = len((entry.description + " " + entry.trigger).split())
        if word_count > _MAX_PROSE_WORDS:
            warnings.append(
                ValidationIssue(
                    "warning",
                    "prose_bloat",
                    f"skill prose exceeds {_MAX_PROSE_WORDS} words ({word_count})",
                )
            )

        return LintReport(
            passed=len(errors) == 0,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    def lint_playbook_entry(
        self,
        entry: PlaybookEntry,
        *,
        promoted_skill_ids: Iterable[str] = (),
    ) -> LintReport:
        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []
        allowed_symbols = set(self._allowed_primitives) | set(promoted_skill_ids)

        tree, issues = self._validator.validate_source(entry.snippet)
        _partition_issues(issues, errors, warnings)
        if tree is not None:
            undef = find_undefined_names(tree, allowed_names=allowed_symbols)
            _partition_issues(undef, errors, warnings)
            search_issues = detect_seeded_search_bugs(tree)
            _partition_issues(search_issues, errors, warnings)
            _check_loop_budget_advisory(tree, entry.snippet, warnings)

        if entry.precondition_code.strip():
            ptree, pissues = self._validator.validate_source(entry.precondition_code)
            _partition_issues(pissues, errors, warnings)
            if ptree is not None:
                pundef = find_undefined_names(ptree, allowed_names=allowed_symbols)
                _partition_issues(pundef, errors, warnings)

        if entry.prose_word_count > _MAX_PROSE_WORDS:
            warnings.append(
                ValidationIssue(
                    "warning",
                    "prose_bloat",
                    f"playbook entry exceeds {_MAX_PROSE_WORDS} words ({entry.prose_word_count}); "
                    "condense to State-Now and move history to changelog",
                )
            )

        for field_name, text in (
            ("trigger", entry.trigger),
            ("why_it_works", entry.why_it_works),
            ("evidence", " ".join(entry.evidence)),
        ):
            if _SEED_LEAK_PATTERN.search(text):
                warnings.append(
                    ValidationIssue(
                        "warning",
                        "seed_id_in_skill_text",
                        f"{field_name} references concrete seed IDs; keep only aggregate rates",
                    )
                )

        return LintReport(
            passed=len(errors) == 0,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )


def _partition_issues(
    issues: list[ValidationIssue],
    errors: list[ValidationIssue],
    warnings: list[ValidationIssue],
) -> None:
    for item in issues:
        if item.severity == "error":
            errors.append(item)
        else:
            warnings.append(item)


def _find_cycle(
    graph: Mapping[str, tuple[str, ...]],
    *,
    start: str,
) -> list[str] | None:
    visited: set[str] = set()
    stack: list[str] = []
    in_stack: set[str] = set()

    def dfs(node: str) -> list[str] | None:
        visited.add(node)
        stack.append(node)
        in_stack.add(node)
        for nxt in graph.get(node, ()):
            if nxt in in_stack:
                idx = stack.index(nxt)
                return stack[idx:] + [nxt]
            if nxt not in visited:
                found = dfs(nxt)
                if found:
                    return found
        stack.pop()
        in_stack.remove(node)
        return None

    return dfs(start)


def _check_loop_budget_advisory(
    tree: ast.Module,
    source: str,
    warnings: list[ValidationIssue],
) -> None:
    has_while = any(isinstance(node, ast.While) for node in ast.walk(tree))
    if has_while and not any(
        tok in source.lower() for tok in ("step", "budget", "limit", "max_", "attempt")
    ):
        warnings.append(
            ValidationIssue(
                "warning",
                "unbounded_loop_advisory",
                "while-loop has no explicit step/attempt budget variable or comment",
            )
        )


__all__ = ["LintReport", "SkillLinter"]
