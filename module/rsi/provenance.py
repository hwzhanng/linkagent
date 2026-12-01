"""Validation provenance sealing and seed-partition auditing (ASPIRE parity)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from module.sim import GreenhouseBackend
from proto.greenhouse import GreenhouseTaskSpec
from .artifacts import sha256_file


class DirtyWorktreeError(RuntimeError):
    """Raised when sealed validation requires a clean git worktree."""


@dataclass(frozen=True, slots=True)
class SeedingAuditReport:
    passed: bool
    disjoint_ok: bool
    unique_ok: bool
    reproducible_ok: bool
    diverse_ok: bool
    issues: tuple[str, ...]
    sampled_signatures: dict[int, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "disjoint_ok": self.disjoint_ok,
            "unique_ok": self.unique_ok,
            "reproducible_ok": self.reproducible_ok,
            "diverse_ok": self.diverse_ok,
            "issues": list(self.issues),
            "sampled_signatures": dict(self.sampled_signatures),
        }


def audit_seed_partitions(
    *,
    dev_seeds: Sequence[int],
    unseen_seeds: Sequence[int],
    heldout_seeds: Sequence[int],
    backend_factory: Callable[[], GreenhouseBackend],
    task_spec: GreenhouseTaskSpec,
    diversity_sample_limit: int = 8,
) -> SeedingAuditReport:
    """Verify the 4 seed-split invariants from ASPIRE's audit_seeding.py:

    1. Partitions are pairwise disjoint (no leakage between dev/unseen/heldout).
    2. Each partition contains unique integer seeds.
    3. Resetting the same seed twice yields identical world signatures.
    4. Distinct seeds yield distinct world layouts (catches broken RNG seeding).
    """

    issues: list[str] = []
    dev_set, unseen_set, heldout_set = set(dev_seeds), set(unseen_seeds), set(heldout_seeds)
    unique_ok = (
        len(dev_set) == len(dev_seeds)
        and len(unseen_set) == len(unseen_seeds)
        and len(heldout_set) == len(heldout_seeds)
    )
    if not unique_ok:
        issues.append("duplicate seeds detected within one or more partitions")

    overlap_du = dev_set & unseen_set
    overlap_dh = dev_set & heldout_set
    overlap_uh = unseen_set & heldout_set
    disjoint_ok = not (overlap_du or overlap_dh or overlap_uh)
    if overlap_du:
        issues.append(f"dev and unseen seeds overlap: {sorted(overlap_du)[:5]}")
    if overlap_dh:
        issues.append(f"dev and heldout seeds overlap: {sorted(overlap_dh)[:5]}")
    if overlap_uh:
        issues.append(f"unseen and heldout seeds overlap: {sorted(overlap_uh)[:5]}")

    sample_seeds = list(dev_seeds[: max(2, diversity_sample_limit // 2)]) + list(
        heldout_seeds[: max(2, diversity_sample_limit // 2)]
    )
    reproducible_ok = True
    signatures: dict[int, str] = {}
    backend = backend_factory()
    try:
        for seed in sample_seeds:
            backend.reset(task_spec, seed)
            sig = backend.scene_signature()
            signatures[seed] = sig
        if sample_seeds:
            probe_seed = sample_seeds[0]
            backend.reset(task_spec, probe_seed)
            sig_repeat = backend.scene_signature()
            if sig_repeat != signatures[probe_seed]:
                reproducible_ok = False
                issues.append(
                    f"seed {probe_seed} is not deterministic across resets "
                    f"({signatures[probe_seed]} != {sig_repeat})"
                )
    finally:
        backend.close()

    unique_sigs = set(signatures.values())
    diverse_ok = len(unique_sigs) == len(signatures) if len(signatures) > 1 else True
    if not diverse_ok:
        issues.append(
            f"distinct seeds produced colliding layouts: {len(unique_sigs)} unique of {len(signatures)}"
        )

    passed = disjoint_ok and unique_ok and reproducible_ok and diverse_ok
    return SeedingAuditReport(
        passed=passed,
        disjoint_ok=disjoint_ok,
        unique_ok=unique_ok,
        reproducible_ok=reproducible_ok,
        diverse_ok=diverse_ok,
        issues=tuple(issues),
        sampled_signatures=signatures,
    )


def seal_validation_environment(
    output_root: str | Path,
    *,
    repo_root: str | Path | None = None,
    library_hash: str,
    require_clean_git: bool = False,
) -> tuple[Path, str]:
    """Write sealed ``environment.json`` with git commit, source hash, and library hash."""

    out = Path(output_root).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    git_commit = "unknown"
    tree_hash = "unknown"
    clean_worktree = False

    if repo_root is not None:
        repo = Path(repo_root).expanduser().resolve()
        status = _try_git(repo, "status", "--porcelain")
        if status is not None:
            clean_worktree = status.strip() == ""
            if require_clean_git and not clean_worktree:
                raise DirtyWorktreeError(
                    "sealed validation requires a clean committed git worktree"
                )
            git_commit = _try_git(repo, "rev-parse", "HEAD") or "unknown"
            tree_hash = _source_tree_sha256(repo)

    payload = {
        "schema_version": 1,
        "sealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "library_hash": library_hash,
        "git_commit": git_commit,
        "git_clean_worktree": clean_worktree,
        "source_tree_sha256": tree_hash,
    }
    env_path = out / "environment.json"
    env_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return env_path, sha256_file(env_path)


def _try_git(repo_root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout.strip()
    except Exception:
        return None


def _source_tree_sha256(repo_root: Path) -> str:
    tracked = _try_git(repo_root, "ls-files")
    if not tracked:
        return "unknown"
    digest = hashlib.sha256()
    for rel in sorted(tracked.splitlines()):
        p = repo_root / rel
        if p.is_file():
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(p.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()[:32]


__all__ = [
    "DirtyWorktreeError",
    "SeedingAuditReport",
    "audit_seed_partitions",
    "seal_validation_environment",
]
