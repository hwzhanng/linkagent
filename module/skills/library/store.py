"""Coordinator-owned persistent Hybrid Skill Library with State-Now & Changelog discipline."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from module.skills.core import AtomicSkillDescriptor, Clock
from module.skills.sandbox import SandboxedCompositeSkill, SkillCodeSandbox
from .linter import LintReport, SkillLinter
from .models import (
    ExecutableSkillEntry,
    MisfitKind,
    PlaybookEntry,
    SkillEditProposal,
    SkillGrade,
    SkillGradeRecord,
    SkillLifecycleState,
    VerificationReport,
    VerificationVerdict,
)


class SkillPromotionError(RuntimeError):
    """Raised when a skill fails verification or lint promotion gates."""


class SkillLibraryStore:
    """File-backed skill repository storing both Executable Skills and Playbook entries.

    Enforces ASPIRE's curation invariants:
    - Exclusive coordinator writes: promotions require a VERIFIED blind VerificationReport
      and zero SkillLinter errors.
    - State-Now overwrites: active files state only what is true now; previous versions
      are archived in ``changelogs/`` instead of bloating active entries.
    - Deterministic ``library_hash`` over all promoted entries for Phase-3 rerun tracking.
    - Bidirectional grading: ``WRONG`` triggers immediate deprecation/repair; ``MISLEADING``
      repairs differently for ``LOUD`` (precondition) vs ``SILENT`` (narrowed trigger).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        allowed_primitives: Iterable[str],
    ) -> None:
        self._root = Path(root).expanduser().resolve()
        self._allowed_primitives = frozenset(allowed_primitives)
        self._linter = SkillLinter(allowed_primitives=self._allowed_primitives)

        self._exec_dir = self._root / "executable"
        self._playbook_dir = self._root / "playbook"
        self._changelog_dir = self._root / "changelogs"
        self._archive_dir = self._root / "archive"
        for d in (
            self._root,
            self._exec_dir,
            self._playbook_dir,
            self._changelog_dir,
            self._archive_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self._executables: dict[str, ExecutableSkillEntry] = {}
        self._playbooks: dict[str, PlaybookEntry] = {}
        self._load_existing()
        self._write_manifest()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def allowed_primitives(self) -> frozenset[str]:
        return self._allowed_primitives

    @property
    def library_hash(self) -> str:
        """Deterministic SHA-256 over all currently PROMOTED executable & playbook entries."""

        digest = hashlib.sha256()
        for skill_id in sorted(self._executables):
            entry = self._executables[skill_id]
            if entry.state is SkillLifecycleState.PROMOTED:
                payload = json.dumps(
                    {
                        "skill_id": entry.skill_id,
                        "version": entry.version,
                        "trigger": entry.trigger,
                        "precondition_code": entry.precondition_code,
                        "code": entry.code,
                        "parameters_schema": entry.parameters_schema,
                        "depends_on_skills": list(entry.depends_on_skills),
                    },
                    sort_keys=True,
                )
                digest.update(payload.encode("utf-8"))
                digest.update(b"\0")
        for entry_id in sorted(self._playbooks):
            entry = self._playbooks[entry_id]
            if entry.state is SkillLifecycleState.PROMOTED:
                payload = json.dumps(
                    {
                        "entry_id": entry.entry_id,
                        "topic": entry.topic,
                        "version": entry.version,
                        "trigger": entry.trigger,
                        "precondition_code": entry.precondition_code,
                        "snippet": entry.snippet,
                    },
                    sort_keys=True,
                )
                digest.update(payload.encode("utf-8"))
                digest.update(b"\0")
        return digest.hexdigest()[:16]

    def list_promoted_executables(self) -> tuple[ExecutableSkillEntry, ...]:
        promoted = [
            e
            for e in self._executables.values()
            if e.state is SkillLifecycleState.PROMOTED
        ]
        return tuple(_topological_sort(promoted))

    def list_promoted_playbooks(
        self,
        *,
        topic: str | None = None,
    ) -> tuple[PlaybookEntry, ...]:
        items = [
            p
            for p in self._playbooks.values()
            if p.state is SkillLifecycleState.PROMOTED
            and (topic is None or p.topic == topic)
        ]
        return tuple(sorted(items, key=lambda item: (item.topic, item.entry_id)))

    def get_executable(self, skill_id: str) -> ExecutableSkillEntry | None:
        return self._executables.get(skill_id)

    def get_playbook(self, entry_id: str) -> PlaybookEntry | None:
        return self._playbooks.get(entry_id)

    def promote_executable_skill(
        self,
        entry: ExecutableSkillEntry,
        *,
        verification: VerificationReport,
    ) -> tuple[ExecutableSkillEntry, LintReport]:
        """Promote a verified executable skill after passing SkillLinter gates."""

        _require_verified(verification, label=f"executable skill {entry.skill_id!r}")
        promoted_ids = {
            sid
            for sid, item in self._executables.items()
            if item.state is SkillLifecycleState.PROMOTED
        }
        dep_graph = {
            sid: item.depends_on_skills
            for sid, item in self._executables.items()
            if item.state is SkillLifecycleState.PROMOTED
        }
        lint = self._linter.lint_executable_skill(
            entry,
            promoted_skill_ids=promoted_ids,
            dependency_graph=dep_graph,
        )
        if not lint.passed:
            summary = "; ".join(f"{e.code}: {e.message}" for e in lint.errors)
            raise SkillPromotionError(
                f"executable skill {entry.skill_id!r} failed lint: {summary}"
            )

        existing = self._executables.get(entry.skill_id)
        next_version = 1 if existing is None else existing.version + 1
        if existing is not None:
            self._append_changelog(
                entry.skill_id,
                reason=f"Replaced v{existing.version} with verified v{next_version} "
                f"(verifier={verification.report_id}, pass={verification.passed_seeds}/{verification.total_seeds})",
                previous_snapshot=existing.as_dict(),
            )
            merged_evidence = _merge_unique(existing.evidence, entry.evidence)
        else:
            merged_evidence = entry.evidence

        promoted = replace(
            entry,
            version=next_version,
            state=SkillLifecycleState.PROMOTED,
            evidence=merged_evidence,
        )
        self._executables[promoted.skill_id] = promoted
        self._save_executable(promoted)
        self._write_manifest()
        return promoted, lint

    def promote_playbook_entry(
        self,
        entry: PlaybookEntry,
        *,
        verification: VerificationReport,
    ) -> tuple[PlaybookEntry, LintReport]:
        """Promote a verified Playbook entry after passing SkillLinter gates."""

        _require_verified(verification, label=f"playbook entry {entry.entry_id!r}")
        promoted_ids = {
            sid
            for sid, item in self._executables.items()
            if item.state is SkillLifecycleState.PROMOTED
        }
        lint = self._linter.lint_playbook_entry(
            entry,
            promoted_skill_ids=promoted_ids,
        )
        if not lint.passed:
            summary = "; ".join(f"{e.code}: {e.message}" for e in lint.errors)
            raise SkillPromotionError(
                f"playbook entry {entry.entry_id!r} failed lint: {summary}"
            )

        existing = self._playbooks.get(entry.entry_id)
        next_version = 1 if existing is None else existing.version + 1
        if existing is not None:
            self._append_changelog(
                entry.entry_id,
                reason=f"Replaced v{existing.version} with verified v{next_version} "
                f"(verifier={verification.report_id})",
                previous_snapshot=existing.as_dict(),
            )
            merged_evidence = _merge_unique(existing.evidence, entry.evidence)
        else:
            merged_evidence = entry.evidence

        promoted = replace(
            entry,
            version=next_version,
            state=SkillLifecycleState.PROMOTED,
            evidence=merged_evidence,
        )
        self._playbooks[promoted.entry_id] = promoted
        self._save_playbook(promoted)
        self._render_topic_markdown(promoted.topic)
        self._write_manifest()
        return promoted, lint

    def apply_verified_edit(
        self,
        edit: SkillEditProposal,
        *,
        verification: VerificationReport,
    ) -> tuple[ExecutableSkillEntry | PlaybookEntry, LintReport]:
        """Apply a blind-verified edit to an existing skill or playbook entry."""

        _require_verified(
            verification,
            label=f"edit for {edit.target_kind} {edit.target_id!r}",
        )
        if edit.target_kind == "executable":
            existing = self._executables.get(edit.target_id)
            if existing is None:
                raise SkillPromotionError(
                    f"cannot edit missing executable skill {edit.target_id!r}"
                )
            patched = replace(
                existing,
                trigger=existing.trigger if edit.updated_trigger is None else edit.updated_trigger,
                precondition_code=(
                    existing.precondition_code
                    if edit.updated_precondition_code is None
                    else edit.updated_precondition_code
                ),
                code=(
                    existing.code
                    if edit.updated_code_or_snippet is None
                    else edit.updated_code_or_snippet
                ),
                limits=_merge_unique(existing.limits, edit.updated_limits),
            )
            return self.promote_executable_skill(patched, verification=verification)

        existing_pb = self._playbooks.get(edit.target_id)
        if existing_pb is None:
            raise SkillPromotionError(
                f"cannot edit missing playbook entry {edit.target_id!r}"
            )
        patched_pb = replace(
            existing_pb,
            trigger=existing_pb.trigger if edit.updated_trigger is None else edit.updated_trigger,
            precondition_code=(
                existing_pb.precondition_code
                if edit.updated_precondition_code is None
                else edit.updated_precondition_code
            ),
            snippet=(
                existing_pb.snippet
                if edit.updated_code_or_snippet is None
                else edit.updated_code_or_snippet
            ),
            limits=_merge_unique(existing_pb.limits, edit.updated_limits),
        )
        return self.promote_playbook_entry(patched_pb, verification=verification)

    def freeze_snapshot(self, snapshot_dir: str | Path) -> tuple[Path, str]:
        """Write an immutable snapshot of all promoted skills + SHA-256 manifest."""

        dest = Path(snapshot_dir).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        exec_out = dest / "executable"
        pb_out = dest / "playbook"
        exec_out.mkdir(parents=True, exist_ok=True)
        pb_out.mkdir(parents=True, exist_ok=True)

        entries: list[dict[str, object]] = []
        for e in self.list_promoted_executables():
            p = exec_out / f"{e.skill_id}.json"
            raw = json.dumps(e.as_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            p.write_text(raw, encoding="utf-8")
            entries.append(
                {
                    "path": f"executable/{e.skill_id}.json",
                    "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                }
            )
        for pb in self.list_promoted_playbooks():
            p = pb_out / f"{pb.entry_id}.json"
            raw = json.dumps(pb.as_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            p.write_text(raw, encoding="utf-8")
            entries.append(
                {
                    "path": f"playbook/{pb.entry_id}.json",
                    "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                }
            )
        manifest_payload = {
            "schema_version": 1,
            "library_hash": self.library_hash,
            "files": entries,
        }
        manifest_raw = json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n"
        manifest_path = dest / "frozen-manifest.json"
        manifest_path.write_text(manifest_raw, encoding="utf-8")
        manifest_sha = hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest()
        (dest / "frozen-manifest.sha256").write_text(
            f"{manifest_sha}  frozen-manifest.json\n", encoding="utf-8"
        )
        return dest, manifest_sha

    def apply_grade(self, record: SkillGradeRecord) -> str:
        """Apply Worker out-of-band grading and perform immediate ASPIRE curation."""

        if record.target_kind == "executable":
            entry = self._executables.get(record.target_id)
            if entry is None:
                return "missing"
            counts = dict(entry.grade_counts)
            counts[record.grade.value] = counts.get(record.grade.value, 0) + 1

            if record.grade is SkillGrade.USEFUL:
                note = f"Confirmed useful on {record.task_id}" + (
                    f": {record.note}" if record.note else ""
                )
                updated = replace(
                    entry,
                    evidence=_merge_unique(entry.evidence, (note,)),
                    grade_counts=counts,
                )
                self._executables[entry.skill_id] = updated
                self._save_executable(updated)
                self._write_manifest()
                return "evidence_added"

            if record.grade is SkillGrade.WRONG:
                self._append_changelog(
                    entry.skill_id,
                    reason=f"Deprecated due to WRONG grade on {record.task_id}: {record.note}",
                    previous_snapshot=entry.as_dict(),
                )
                updated = replace(
                    entry,
                    state=SkillLifecycleState.DEPRECATED,
                    limits=_merge_unique(
                        entry.limits, (f"Deprecated on {record.task_id}: {record.note}",)
                    ),
                    grade_counts=counts,
                )
                self._executables[entry.skill_id] = updated
                self._save_executable(updated)
                self._archive_snapshot(entry.skill_id, updated.as_dict())
                self._write_manifest()
                return "deprecated_wrong"

            if record.grade is SkillGrade.MISLEADING:
                updated = _repair_misleading_executable(entry, record, counts)
                self._append_changelog(
                    entry.skill_id,
                    reason=f"Repaired MISLEADING ({record.misfit_kind}) on {record.task_id}: {record.note}",
                    previous_snapshot=entry.as_dict(),
                )
                if counts["misleading"] >= 3 and counts["misleading"] > counts["useful"]:
                    updated = replace(updated, state=SkillLifecycleState.DEPRECATED)
                    action = "deprecated_repeated_misleading"
                else:
                    action = "repaired_misleading"
                self._executables[entry.skill_id] = updated
                self._save_executable(updated)
                self._write_manifest()
                return action

            # NOT_APPLICABLE
            updated = replace(entry, grade_counts=counts)
            self._executables[entry.skill_id] = updated
            self._save_executable(updated)
            self._write_manifest()
            return "recorded_na"

        # Playbook target
        pentry = self._playbooks.get(record.target_id)
        if pentry is None:
            return "missing"
        counts = dict(pentry.grade_counts)
        counts[record.grade.value] = counts.get(record.grade.value, 0) + 1

        if record.grade is SkillGrade.USEFUL:
            note = f"Confirmed useful on {record.task_id}" + (
                f": {record.note}" if record.note else ""
            )
            updated_p = replace(
                pentry,
                evidence=_merge_unique(pentry.evidence, (note,)),
                grade_counts=counts,
            )
            action = "evidence_added"
        elif record.grade is SkillGrade.WRONG:
            self._append_changelog(
                pentry.entry_id,
                reason=f"Deprecated due to WRONG grade on {record.task_id}: {record.note}",
                previous_snapshot=pentry.as_dict(),
            )
            updated_p = replace(
                pentry,
                state=SkillLifecycleState.DEPRECATED,
                limits=_merge_unique(
                    pentry.limits, (f"Deprecated on {record.task_id}: {record.note}",)
                ),
                grade_counts=counts,
            )
            self._archive_snapshot(pentry.entry_id, updated_p.as_dict())
            action = "deprecated_wrong"
        elif record.grade is SkillGrade.MISLEADING:
            updated_p = _repair_misleading_playbook(pentry, record, counts)
            self._append_changelog(
                pentry.entry_id,
                reason=f"Repaired MISLEADING ({record.misfit_kind}) on {record.task_id}: {record.note}",
                previous_snapshot=pentry.as_dict(),
            )
            if counts["misleading"] >= 3 and counts["misleading"] > counts["useful"]:
                updated_p = replace(updated_p, state=SkillLifecycleState.DEPRECATED)
                action = "deprecated_repeated_misleading"
            else:
                action = "repaired_misleading"
        else:
            updated_p = replace(pentry, grade_counts=counts)
            action = "recorded_na"

        self._playbooks[pentry.entry_id] = updated_p
        self._save_playbook(updated_p)
        self._render_topic_markdown(updated_p.topic)
        self._write_manifest()
        return action

    def lint_all(self) -> dict[str, LintReport]:
        """Run SkillLinter across every currently promoted executable and playbook entry."""

        promoted_ids = {
            e.skill_id
            for e in self._executables.values()
            if e.state is SkillLifecycleState.PROMOTED
        }
        dep_graph = {
            e.skill_id: e.depends_on_skills
            for e in self._executables.values()
            if e.state is SkillLifecycleState.PROMOTED
        }
        reports: dict[str, LintReport] = {}
        for entry in self.list_promoted_executables():
            reports[f"executable:{entry.skill_id}"] = self._linter.lint_executable_skill(
                entry,
                promoted_skill_ids=promoted_ids,
                dependency_graph=dep_graph,
            )
        for pentry in self.list_promoted_playbooks():
            reports[f"playbook:{pentry.entry_id}"] = self._linter.lint_playbook_entry(
                pentry,
                promoted_skill_ids=promoted_ids,
            )
        return reports

    def build_runtime_skill_callables(
        self,
        *,
        sandbox: SkillCodeSandbox,
        primitives: Mapping[str, Callable[..., Any]],
        clock: Clock | None = None,
    ) -> tuple[dict[str, SandboxedCompositeSkill], dict[str, Callable[..., Any]]]:
        """Instantiate all promoted executable skills in DAG order for sandbox & Agent reuse."""

        atomic_skills: dict[str, SandboxedCompositeSkill] = {}
        callables: dict[str, Callable[..., Any]] = {}
        for entry in self.list_promoted_executables():
            deps = {dep: callables[dep] for dep in entry.depends_on_skills if dep in callables}
            descriptor = AtomicSkillDescriptor(
                skill_id=entry.skill_id,
                version=f"{entry.version}.0.0",
                description=entry.description,
                effectful=True,
                required_resources=("sim",),
                hardware_approved=False,
            )
            skill = SandboxedCompositeSkill(
                descriptor=descriptor,
                source=entry.code,
                sandbox=sandbox,
                primitives=primitives,
                promoted_skills=deps,
                clock=clock,
            )
            atomic_skills[entry.skill_id] = skill

            def _make_callable(
                _source: str = entry.code,
                _deps: Mapping[str, Callable[..., Any]] = deps,
                _skill_id: str = entry.skill_id,
            ) -> Callable[..., Any]:
                def _invoke(**kwargs: Any) -> Any:
                    res = sandbox.execute_skill(
                        _source,
                        params=kwargs,
                        primitives=primitives,
                        promoted_skills=_deps,
                    )
                    if not res.ok:
                        raise RuntimeError(
                            f"skill {_skill_id!r} failed: {res.error_message}"
                        )
                    return res.output

                return _invoke

            callables[entry.skill_id] = _make_callable()
        return atomic_skills, callables

    def render_agent_brief(self, *, max_chars: int = 12_000) -> str:
        """Render State-Now summary of promoted executable skills + playbook for prompts."""

        lines: list[str] = [
            f"# Active Skill Library (hash={self.library_hash})",
            "",
            "## Promoted Executable Skills (callable directly as functions/tools)",
        ]
        executables = self.list_promoted_executables()
        if not executables:
            lines.append("- (none promoted yet)")
        for e in executables:
            params = ", ".join(sorted(e.parameters_schema.get("properties", {}).keys()))
            lines.append(
                f"- `{e.skill_id}({params})` [v{e.version}, useful={e.grade_counts.get('useful', 0)}]: "
                f"{e.description} | Trigger: {e.trigger}"
            )
            if e.precondition_code.strip():
                lines.append(f"  Precondition: `{e.precondition_code.strip()}`")
            if e.limits:
                lines.append(f"  Limits: {'; '.join(e.limits)}")

        lines.extend(["", "## Promoted Playbook Guidance (State-Now)"])
        playbooks = self.list_promoted_playbooks()
        if not playbooks:
            lines.append("- (none promoted yet)")
        for p in playbooks:
            lines.append(
                f"### [{p.topic}] {p.title} (`{p.entry_id}` v{p.version}, useful={p.grade_counts.get('useful', 0)})"
            )
            lines.append(f"- **Trigger**: {p.trigger}")
            if p.precondition_code.strip():
                lines.append(f"- **Precondition**: `{p.precondition_code.strip()}`")
            lines.append(f"- **Why**: {p.why_it_works}")
            lines.append("```python")
            lines.append(p.snippet.strip())
            lines.append("```")
            if p.evidence:
                lines.append(f"- **Evidence**: {'; '.join(p.evidence)}")
            if p.limits:
                lines.append(f"- **Limits**: {'; '.join(p.limits)}")
            lines.append("")

        text = "\n".join(lines)
        if len(text) > max_chars:
            return text[: max_chars - 32] + "\n... [skill brief truncated]"
        return text

    def _load_existing(self) -> None:
        for path in sorted(self._exec_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = ExecutableSkillEntry.from_dict(data)
            self._executables[entry.skill_id] = entry
        for path in sorted(self._playbook_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = PlaybookEntry.from_dict(data)
            self._playbooks[entry.entry_id] = entry

    def _save_executable(self, entry: ExecutableSkillEntry) -> None:
        (self._exec_dir / f"{entry.skill_id}.json").write_text(
            json.dumps(entry.as_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (self._exec_dir / f"{entry.skill_id}.py").write_text(
            f'"""Skill {entry.skill_id} v{entry.version} ({entry.state.value}).\n\n'
            f'Trigger: {entry.trigger}\n"""\n\n{entry.code.strip()}\n',
            encoding="utf-8",
        )

    def _save_playbook(self, entry: PlaybookEntry) -> None:
        (self._playbook_dir / f"{entry.entry_id}.json").write_text(
            json.dumps(entry.as_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _render_topic_markdown(self, topic: str) -> None:
        entries = self.list_promoted_playbooks(topic=topic)
        lines = [f"# Playbook Topic: {topic}", ""]
        for p in entries:
            lines.append(f"## {p.title} (`{p.entry_id}` v{p.version})")
            lines.append(f"- **Trigger**: {p.trigger}")
            if p.precondition_code.strip():
                lines.append(f"- **Precondition**: `{p.precondition_code.strip()}`")
            lines.append(f"- **Why**: {p.why_it_works}")
            lines.append("")
            lines.append("```python")
            lines.append(p.snippet.strip())
            lines.append("```")
            if p.evidence:
                lines.append(f"- **Evidence**: {'; '.join(p.evidence)}")
            if p.limits:
                lines.append(f"- **Limits**: {'; '.join(p.limits)}")
            lines.append("")
        (self._playbook_dir / f"{topic}.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    def _append_changelog(
        self,
        item_id: str,
        *,
        reason: str,
        previous_snapshot: Mapping[str, Any],
    ) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        path = self._changelog_dir / f"{item_id}-changelog.md"
        block = (
            f"## {stamp} — {reason}\n\n"
            f"```json\n{json.dumps(previous_snapshot, indent=2, ensure_ascii=False)}\n```\n\n"
        )
        with path.open("a", encoding="utf-8") as handle:
            handle.write(block)

    def _archive_snapshot(self, item_id: str, snapshot: Mapping[str, Any]) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self._archive_dir / f"{item_id}_{stamp}.json"
        path.write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _write_manifest(self) -> None:
        promoted_exec = [e.skill_id for e in self.list_promoted_executables()]
        promoted_pb = [p.entry_id for p in self.list_promoted_playbooks()]
        manifest = {
            "schema_version": 1,
            "library_hash": self.library_hash,
            "promoted_executable_skills": promoted_exec,
            "promoted_playbook_entries": promoted_pb,
            "counts": {
                "executable_promoted": len(promoted_exec),
                "executable_total": len(self._executables),
                "playbook_promoted": len(promoted_pb),
                "playbook_total": len(self._playbooks),
            },
        }
        (self._root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _require_verified(verification: VerificationReport, *, label: str) -> None:
    if not isinstance(verification, VerificationReport):
        raise TypeError("verification must be a VerificationReport")
    if not verification.reading_rules_ok:
        raise SkillPromotionError(
            f"refusing to promote {label}: verifier violated reading isolation rules"
        )
    if verification.verdict is not VerificationVerdict.VERIFIED:
        raise SkillPromotionError(
            f"refusing to promote {label}: verifier verdict is {verification.verdict.value!r}"
        )


def _merge_unique(existing: tuple[str, ...], added: tuple[str, ...]) -> tuple[str, ...]:
    seen = set(existing)
    merged = list(existing)
    for item in added:
        if item not in seen:
            merged.append(item)
            seen.add(item)
    return tuple(merged)


def _repair_misleading_executable(
    entry: ExecutableSkillEntry,
    record: SkillGradeRecord,
    counts: dict[str, int],
) -> ExecutableSkillEntry:
    # ASPIRE rule 6a: loud misfit -> keep broad trigger & add runnable precondition;
    # silent misfit -> narrow trigger hard & document validated scope.
    if record.misfit_kind is MisfitKind.SILENT:
        new_trigger = (
            record.suggested_trigger.strip()
            if record.suggested_trigger.strip()
            else f"{entry.trigger} [scoped: exclude {record.task_id} misfit]"
        )
        return replace(
            entry,
            version=entry.version + 1,
            trigger=new_trigger,
            limits=_merge_unique(
                entry.limits,
                (f"Silent misfit on {record.task_id}: {record.note}",),
            ),
            grade_counts=counts,
        )
    new_precondition = (
        record.suggested_precondition.strip()
        if record.suggested_precondition.strip()
        else entry.precondition_code
    )
    return replace(
        entry,
        version=entry.version + 1,
        precondition_code=new_precondition,
        limits=_merge_unique(
            entry.limits,
            (f"Loud misfit on {record.task_id}: {record.note}",),
        ),
        grade_counts=counts,
    )


def _repair_misleading_playbook(
    entry: PlaybookEntry,
    record: SkillGradeRecord,
    counts: dict[str, int],
) -> PlaybookEntry:
    if record.misfit_kind is MisfitKind.SILENT:
        new_trigger = (
            record.suggested_trigger.strip()
            if record.suggested_trigger.strip()
            else f"{entry.trigger} [scoped: exclude {record.task_id} misfit]"
        )
        return replace(
            entry,
            version=entry.version + 1,
            trigger=new_trigger,
            limits=_merge_unique(
                entry.limits,
                (f"Silent misfit on {record.task_id}: {record.note}",),
            ),
            grade_counts=counts,
        )
    new_precondition = (
        record.suggested_precondition.strip()
        if record.suggested_precondition.strip()
        else entry.precondition_code
    )
    return replace(
        entry,
        version=entry.version + 1,
        precondition_code=new_precondition,
        limits=_merge_unique(
            entry.limits,
            (f"Loud misfit on {record.task_id}: {record.note}",),
        ),
        grade_counts=counts,
    )


def _topological_sort(entries: list[ExecutableSkillEntry]) -> list[ExecutableSkillEntry]:
    by_id = {e.skill_id: e for e in entries}
    ordered: list[ExecutableSkillEntry] = []
    visited: set[str] = set()

    def visit(sid: str) -> None:
        if sid in visited or sid not in by_id:
            return
        visited.add(sid)
        for dep in by_id[sid].depends_on_skills:
            visit(dep)
        ordered.append(by_id[sid])

    for sid in sorted(by_id):
        visit(sid)
    return ordered


__all__ = ["SkillLibraryStore", "SkillPromotionError"]
