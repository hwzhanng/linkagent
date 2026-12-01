"""Immutable episode artifact recording and failure-mode clustering for RSI."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
import uuid

from module.skills.sandbox import PrimitiveCallTrace
from proto.greenhouse import EpisodeOutcome


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class RecordedRunArtifact:
    run_dir: Path
    outcome: EpisodeOutcome
    keyframe_paths: tuple[Path, ...]
    manifest_path: Path


class RunArtifactRecorder:
    """Write immutable, SHA-256-manifested episode artifacts modeled after ASPIRE."""

    def __init__(self, output_root: str | Path) -> None:
        self._root = Path(output_root).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def record_episode(
        self,
        *,
        task_id: str,
        seed: int,
        partition: str,
        library_hash: str,
        program_source: str,
        program_stdout: str,
        calls: Sequence[PrimitiveCallTrace],
        outcome: EpisodeOutcome,
        oracle_evidence: Mapping[str, Any],
        keyframes: Mapping[str, bytes] | None = None,
    ) -> RecordedRunArtifact:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
        run_dir = self._root / task_id / f"{seed:04d}" / run_id
        for sub in ("source", "trace", "evaluation", "media/keyframes"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)

        # 1. Initial run metadata (status -> in_progress -> completed)
        run_meta = {
            "schema_version": 1,
            "run_id": run_id,
            "task_id": task_id,
            "seed": seed,
            "partition": partition,
            "library_hash": library_hash,
            "status": "in_progress",
            "created_utc": stamp,
        }
        _write_json(run_dir / "run.json", run_meta)

        # 2. Exact executed program + provenance hash
        program_bytes = program_source.encode("utf-8")
        (run_dir / "source" / "program.py").write_bytes(program_bytes)
        _write_json(
            run_dir / "source" / "provenance.json",
            {
                "program_sha256": sha256_bytes(program_bytes),
                "library_hash": library_hash,
                "partition": partition,
            },
        )

        # 3. Call trace JSONL + bounded stdout
        trace_lines = [
            json.dumps(call.as_dict(), ensure_ascii=False) for call in calls
        ]
        (run_dir / "trace" / "calls.jsonl").write_text(
            "\n".join(trace_lines) + ("\n" if trace_lines else ""),
            encoding="utf-8",
        )
        (run_dir / "trace" / "stdout.txt").write_text(
            program_stdout, encoding="utf-8"
        )

        # 4. Optional RGB PNG keyframes
        keyframe_paths: list[Path] = []
        if keyframes:
            for label, png_bytes in sorted(keyframes.items()):
                if not png_bytes:
                    continue
                safe_label = "".join(
                    ch if ch.isalnum() or ch in ("_", "-") else "_"
                    for ch in label
                )
                kf_path = run_dir / "media" / "keyframes" / f"{safe_label}.png"
                kf_path.write_bytes(png_bytes)
                keyframe_paths.append(kf_path)

        # 5. Host-only oracle summary & operational outcome
        _write_json(run_dir / "evaluation" / "oracle.json", dict(oracle_evidence))
        _write_json(run_dir / "outcome.json", outcome.as_dict())

        # 6. Mark finalized & write SHA-256 manifest over all files
        run_meta["status"] = "completed"
        _write_json(run_dir / "run.json", run_meta)

        manifest_entries: list[dict[str, object]] = []
        for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
            rel = path.relative_to(run_dir).as_posix()
            if rel == "manifest.json":
                continue
            manifest_entries.append(
                {
                    "path": rel,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        manifest_path = run_dir / "manifest.json"
        _write_json(
            manifest_path,
            {
                "schema_version": 1,
                "run_id": run_id,
                "files": manifest_entries,
            },
        )
        return RecordedRunArtifact(
            run_dir=run_dir,
            outcome=outcome,
            keyframe_paths=tuple(keyframe_paths),
            manifest_path=manifest_path,
        )


@dataclass(frozen=True, slots=True)
class FailureCluster:
    """Aggregated failure mode across a batch of seeds (debug by mode, never by seed)."""

    detail_code: str
    failing_primitive: str | None
    program_ok: bool
    count: int
    fraction_of_failures: float
    sample_termination: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "detail_code": self.detail_code,
            "failing_primitive": self.failing_primitive,
            "program_ok": self.program_ok,
            "count": self.count,
            "fraction_of_failures": round(self.fraction_of_failures, 4),
            "sample_termination": self.sample_termination,
        }


def cluster_failures(outcomes: Sequence[EpisodeOutcome]) -> tuple[FailureCluster, ...]:
    """Group failed episodes by ``(detail_code, failing_primitive, program_ok)``."""

    failed = [o for o in outcomes if not o.task_success]
    if not failed:
        return ()
    buckets: dict[tuple[str, str | None, bool], list[EpisodeOutcome]] = defaultdict(list)
    for o in failed:
        key = (o.detail_code or "unknown_failure", o.failing_primitive, o.program_ok)
        buckets[key].append(o)

    total_failed = len(failed)
    clusters = [
        FailureCluster(
            detail_code=key[0],
            failing_primitive=key[1],
            program_ok=key[2],
            count=len(items),
            fraction_of_failures=len(items) / total_failed,
            sample_termination=items[0].termination_reason,
        )
        for key, items in buckets.items()
    ]
    clusters.sort(key=lambda c: (-c.count, c.detail_code))
    return tuple(clusters)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "FailureCluster",
    "RecordedRunArtifact",
    "RunArtifactRecorder",
    "cluster_failures",
    "sha256_bytes",
    "sha256_file",
]
