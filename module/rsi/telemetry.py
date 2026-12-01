"""Campaign cost and stall accounting modeled after ASPIRE's trace_stats.py."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CampaignCostReport:
    run_root: str
    total_episodes: int
    total_sim_steps: int
    wall_span_s: float
    wall_active_s: float
    wall_stalled_s: float
    stall_gap_s: float
    by_partition: dict[str, dict[str, Any]]
    by_primitive: dict[str, dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_root": self.run_root,
            "total_episodes": self.total_episodes,
            "total_sim_steps": self.total_sim_steps,
            "wall_span_s": round(self.wall_span_s, 3),
            "wall_active_s": round(self.wall_active_s, 3),
            "wall_stalled_s": round(self.wall_stalled_s, 3),
            "stall_gap_s": self.stall_gap_s,
            "by_partition": self.by_partition,
            "by_primitive": self.by_primitive,
        }


def summarize_campaign_costs(
    run_root: str | Path,
    *,
    stall_gap_s: float = 900.0,
) -> CampaignCostReport:
    """Scan finalized episode artifacts under ``run_root`` for wall, sim-step, and primitive stats."""

    root = Path(run_root).expanduser().resolve()
    timestamps: list[float] = []
    part_episodes: Counter[str] = Counter()
    part_passes: Counter[str] = Counter()
    part_steps: Counter[str] = Counter()
    part_wall: defaultdict[str, float] = defaultdict(float)

    prim_calls: Counter[str] = Counter()
    prim_failures: Counter[str] = Counter()
    prim_duration: defaultdict[str, float] = defaultdict(float)

    total_episodes = 0
    total_steps = 0

    for outcome_path in sorted(root.rglob("outcome.json")):
        run_dir = outcome_path.parent
        run_json = run_dir / "run.json"
        if not run_json.is_file():
            continue
        try:
            outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
            meta = json.loads(run_json.read_text(encoding="utf-8"))
        except Exception:
            continue

        partition = str(meta.get("partition", "unknown"))
        total_episodes += 1
        steps = int(outcome.get("steps_used", 0))
        total_steps += steps
        part_episodes[partition] += 1
        part_steps[partition] += steps
        part_wall[partition] += float(outcome.get("wall_time_s", 0.0))
        if outcome.get("task_success"):
            part_passes[partition] += 1

        created = meta.get("created_utc")
        if isinstance(created, str) and created:
            try:
                ts = datetime.strptime(created, "%Y%m%dT%H%M%SZ").timestamp()
                timestamps.append(ts)
            except ValueError:
                pass

        calls_path = run_dir / "trace" / "calls.jsonl"
        if calls_path.is_file():
            for line in calls_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    c = json.loads(line)
                except ValueError:
                    continue
                name = str(c.get("name", "unknown"))
                prim_calls[name] += 1
                if not c.get("ok", True):
                    prim_failures[name] += 1
                prim_duration[name] += float(c.get("duration_s", 0.0))

    span_s = 0.0
    stalled_s = 0.0
    if len(timestamps) >= 2:
        timestamps.sort()
        span_s = max(0.0, timestamps[-1] - timestamps[0])
        for i in range(1, len(timestamps)):
            gap = timestamps[i] - timestamps[i - 1]
            if gap > stall_gap_s:
                stalled_s += gap
    active_s = max(0.0, span_s - stalled_s)

    by_partition = {
        part: {
            "episodes": part_episodes[part],
            "passes": part_passes[part],
            "pass_rate": round(part_passes[part] / part_episodes[part], 4),
            "sim_steps": part_steps[part],
            "sim_wall_s": round(part_wall[part], 4),
        }
        for part in sorted(part_episodes)
    }
    by_primitive = {
        name: {
            "calls": prim_calls[name],
            "failures": prim_failures[name],
            "failure_rate": round(prim_failures[name] / prim_calls[name], 4),
            "duration_s": round(prim_duration[name], 4),
        }
        for name in sorted(prim_calls)
    }
    return CampaignCostReport(
        run_root=str(root),
        total_episodes=total_episodes,
        total_sim_steps=total_steps,
        wall_span_s=span_s,
        wall_active_s=active_s,
        wall_stalled_s=stalled_s,
        stall_gap_s=float(stall_gap_s),
        by_partition=by_partition,
        by_primitive=by_primitive,
    )


__all__ = ["CampaignCostReport", "summarize_campaign_costs"]
