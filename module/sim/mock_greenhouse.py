"""Large-scale deterministic procedural Greenhouse + Sorting Workbench simulator.

Simulates 6 greenhouse aisles/zones x 20 plant bays = 120 plants and 1,200+ tomatoes
plus a 3-bin sorting workbench, with realistic physical failure modes (out-of-reach,
leaf occlusion requiring multi-view inspection + angled approach, grip-force slip or
bruising, silent wrong-bin sorting errors, and step-budget exhaustion).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Any

from proto.greenhouse import GreenhouseTaskSpec
from .keyframe_png import encode_rgb_png
from .ports import PUBLIC_PRIMITIVE_NAMES


@dataclass
class _TomatoEntity:
    tomato_id: str
    zone_id: str
    bay_index: int
    cluster_id: str
    position_xyz: tuple[float, float, float]
    ripeness: float
    diameter_mm: float
    defect: bool
    occlusion_front: float
    occlusion_side_left: float
    occlusion_side_right: float
    optimal_viewpoint: str
    detached: bool = False
    bruised: bool = False
    sorted_bin: str | None = None

    @property
    def true_grade(self) -> str:
        if self.defect or self.bruised or self.ripeness < 0.65:
            return "defect"
        if self.ripeness >= 0.80 and self.diameter_mm >= 50.0:
            return "grade_a"
        return "grade_b"

    def effective_occlusion(self, approach_axis: tuple[float, float, float]) -> float:
        ax, ay, _az = approach_axis
        if abs(ay) > abs(ax) and ay > 0.3:
            return self.occlusion_side_left
        if abs(ay) > abs(ax) and ay < -0.3:
            return self.occlusion_side_right
        return self.occlusion_front


_VIEWPOINT_AXES: dict[str, tuple[float, float, float]] = {
    "front": (1.0, 0.0, 0.0),
    "side_left": (0.25, 0.96, 0.0),
    "side_right": (0.25, -0.96, 0.0),
}

_BIN_SPECS: dict[str, dict[str, Any]] = {
    "bin_grade_a": {"expected_grade": "grade_a", "capacity": 24, "label": "Ripe Grade A (>=0.80 ripeness, >=50mm, no defect)"},
    "bin_grade_b": {"expected_grade": "grade_b", "capacity": 24, "label": "Ripe Grade B (0.65-0.80 or <50mm, no defect)"},
    "bin_defect": {"expected_grade": "defect", "capacity": 24, "label": "Unripe / Defect / Bruised"},
}


class MockGreenhouseBackend:
    """Fast, deterministic 120-plant / 1,200-tomato greenhouse simulation backend."""

    def __init__(
        self,
        *,
        num_zones: int = 6,
        bays_per_zone: int = 20,
        tomatoes_per_plant: int = 10,
    ) -> None:
        self._num_zones = num_zones
        self._bays_per_zone = bays_per_zone
        self._tomatoes_per_plant = tomatoes_per_plant
        self._zones = tuple(f"zone_{chr(ord('a') + i)}" for i in range(num_zones))

        self._task_spec: GreenhouseTaskSpec | None = None
        self._seed: int = 0
        self._tomatoes: dict[str, _TomatoEntity] = {}
        self._clusters: dict[str, list[str]] = {}
        self._robot_location: str = "home"
        self._robot_bay: int = 0
        self._holding_id: str | None = None
        self._bins: dict[str, list[str]] = {}
        self._steps: int = 0
        self._inspected_clusters: set[str] = set()
        self._observed_ripe_ids: set[str] = set()
        self._last_failure_detail: str | None = None
        self._last_failing_primitive: str | None = None
        self._closed: bool = False

    def reset(self, task_spec: GreenhouseTaskSpec, seed: int) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("MockGreenhouseBackend is closed")
        self._task_spec = task_spec
        self._seed = int(seed)
        rng = random.Random(self._seed * 10_007 + sum(ord(c) for c in task_spec.task_id))

        self._tomatoes.clear()
        self._clusters.clear()
        self._inspected_clusters.clear()
        self._observed_ripe_ids.clear()
        self._bins = {bin_id: [] for bin_id in _BIN_SPECS}
        self._robot_location = "home"
        self._robot_bay = 0
        self._holding_id = None
        self._steps = 0
        self._last_failure_detail = None
        self._last_failing_primitive = None

        counter = 0
        for z_idx, zone_id in enumerate(self._zones):
            for bay in range(self._bays_per_zone):
                cluster_id = f"{zone_id}_bay{bay:02d}_c0"
                c_members: list[str] = []
                for t_idx in range(self._tomatoes_per_plant):
                    counter += 1
                    tid = f"tom_{counter:04d}"
                    ripeness = round(rng.uniform(0.25, 0.98), 3)
                    diameter = round(rng.uniform(38.0, 68.0), 1)
                    defect = rng.random() < 0.14
                    occ_front = round(rng.uniform(0.05, 0.90), 3)
                    occ_left = round(rng.uniform(0.05, 0.85), 3)
                    occ_right = round(rng.uniform(0.05, 0.85), 3)
                    # Guarantee at least one clear side viewpoint for occluded fruit
                    best_side = "side_left" if occ_left <= occ_right else "side_right"
                    if occ_front > 0.55:
                        if best_side == "side_left":
                            occ_left = round(rng.uniform(0.05, 0.30), 3)
                        else:
                            occ_right = round(rng.uniform(0.05, 0.30), 3)
                    best_vp = min(
                        (
                            ("front", occ_front),
                            ("side_left", occ_left),
                            ("side_right", occ_right),
                        ),
                        key=lambda pair: pair[1],
                    )[0]
                    pos = (
                        round(z_idx * 2.2 + rng.uniform(-0.15, 0.15), 3),
                        round(bay * 0.65 + rng.uniform(-0.12, 0.12), 3),
                        round(0.65 + (t_idx % 5) * 0.18 + rng.uniform(-0.04, 0.04), 3),
                    )
                    ent = _TomatoEntity(
                        tomato_id=tid,
                        zone_id=zone_id,
                        bay_index=bay,
                        cluster_id=cluster_id,
                        position_xyz=pos,
                        ripeness=ripeness,
                        diameter_mm=diameter,
                        defect=defect,
                        occlusion_front=occ_front,
                        occlusion_side_left=occ_left,
                        occlusion_side_right=occ_right,
                        optimal_viewpoint=best_vp,
                    )
                    self._tomatoes[tid] = ent
                    c_members.append(tid)
                self._clusters[cluster_id] = c_members

        # Guarantee solvability of target task in target_zones regardless of seed
        self._ensure_task_solvable(task_spec, rng)

        return {
            "task_id": task_spec.task_id,
            "zones": list(self._zones),
            "bays_per_zone": self._bays_per_zone,
            "total_plants": self._num_zones * self._bays_per_zone,
            "robot_location": self._robot_location,
            "max_steps": task_spec.max_steps,
        }

    def scene_signature(self) -> str:
        digest = hashlib.sha256()
        for tid in sorted(self._tomatoes)[:60]:
            t = self._tomatoes[tid]
            digest.update(
                f"{tid}:{t.position_xyz}:{t.ripeness}:{t.occlusion_front}:{t.defect}\n".encode()
            )
        return digest.hexdigest()[:16]

    def steps_used(self) -> int:
        return self._steps

    def public_primitives(self) -> Mapping[str, Callable[..., Any]]:
        primitives: dict[str, Callable[..., Any]] = {
            "get_task_context": self._prim_get_task_context,
            "get_robot_state": self._prim_get_robot_state,
            "list_zones": self._prim_list_zones,
            "navigate_to_zone": self._prim_navigate_to_zone,
            "scan_zone": self._prim_scan_zone,
            "inspect_cluster": self._prim_inspect_cluster,
            "check_reachability": self._prim_check_reachability,
            "pick_tomato": self._prim_pick_tomato,
            "navigate_to_workbench": self._prim_navigate_to_workbench,
            "inspect_workbench": self._prim_inspect_workbench,
            "place_in_bin": self._prim_place_in_bin,
            "retract_safe": self._prim_retract_safe,
        }
        assert frozenset(primitives) == PUBLIC_PRIMITIVE_NAMES
        return primitives

    def evaluate_oracle(self) -> Mapping[str, Any]:
        """Host-only ground-truth evaluation."""

        spec = self._require_spec()
        budget_ok = self._steps <= spec.max_steps
        sorted_all = [
            (bin_id, self._tomatoes[tid])
            for bin_id, tids in self._bins.items()
            for tid in tids
        ]
        correctly_sorted = [
            (bin_id, ent)
            for bin_id, ent in sorted_all
            if _BIN_SPECS[bin_id]["expected_grade"] == ent.true_grade and not ent.bruised
        ]
        wrong_bin = [
            (bin_id, ent)
            for bin_id, ent in sorted_all
            if _BIN_SPECS[bin_id]["expected_grade"] != ent.true_grade
        ]
        bruised_count = sum(1 for t in self._tomatoes.values() if t.bruised)
        detached_unbruised_ripe = [
            t
            for t in self._tomatoes.values()
            if t.detached and not t.bruised and t.true_grade == "grade_a"
        ]
        detached_occluded_ripe = [
            t
            for t in detached_unbruised_ripe
            if t.occlusion_front > 0.55
        ]

        success = False
        detail_code = self._last_failure_detail
        failing_primitive = self._last_failing_primitive

        if not budget_ok:
            success = False
            detail_code = "step_budget_exceeded"
        elif spec.goal_type == "locate_ripe":
            valid = [
                tid
                for tid in self._observed_ripe_ids
                if self._tomatoes[tid].zone_id in spec.target_zones
                and self._tomatoes[tid].true_grade == "grade_a"
            ]
            success = len(valid) >= spec.target_count and len(self._inspected_clusters) >= 1
            if not success and detail_code is None:
                detail_code = "target_not_inspected"
        elif spec.goal_type == "pick_ripe":
            success = len(detached_unbruised_ripe) >= spec.target_count
            if not success and detail_code is None:
                detail_code = "fruit_bruised" if bruised_count > 0 else "target_not_picked"
        elif spec.goal_type == "pick_occluded":
            success = len(detached_occluded_ripe) >= spec.target_count
            if not success and detail_code is None:
                detail_code = "occluded_target_not_picked"
        elif spec.goal_type == "harvest_and_sort_one":
            grade_a_sorted = [
                ent for bin_id, ent in correctly_sorted if bin_id == "bin_grade_a"
            ]
            success = len(grade_a_sorted) >= spec.target_count and len(wrong_bin) == 0
            if not success:
                if wrong_bin:
                    detail_code = "wrong_sorting_bin"
                    failing_primitive = "place_in_bin"
                elif detail_code is None:
                    detail_code = "not_sorted_at_workbench"
        elif spec.goal_type in {"multi_grade_sort", "batch_harvest_and_sort"}:
            sorted_grades = {
                _BIN_SPECS[bin_id]["expected_grade"] for bin_id, _ in correctly_sorted
            }
            grades_covered = set(spec.required_grades).issubset(sorted_grades)
            success = (
                len(correctly_sorted) >= spec.target_count
                and grades_covered
                and len(wrong_bin) == 0
                and bruised_count == 0
            )
            if not success:
                if wrong_bin:
                    detail_code = "wrong_sorting_bin"
                    failing_primitive = "place_in_bin"
                elif bruised_count > 0:
                    detail_code = "fruit_bruised"
                    failing_primitive = "pick_tomato"
                elif not grades_covered and detail_code is None:
                    detail_code = "missing_required_grade"
                elif detail_code is None:
                    detail_code = "insufficient_sorted_count"

        return {
            "task_success": success,
            "steps_used": self._steps,
            "max_steps": spec.max_steps,
            "budget_ok": budget_ok,
            "correctly_sorted_count": len(correctly_sorted),
            "wrong_bin_count": len(wrong_bin),
            "bruised_count": bruised_count,
            "detached_grade_a_count": len(detached_unbruised_ripe),
            "detail_code": None if success else (detail_code or "goal_unmet"),
            "failing_primitive": None if success else failing_primitive,
        }

    def capture_keyframe(self, label: str = "view") -> bytes | None:
        """Render a compact 64x48 top-down greenhouse schematic RGB PNG keyframe."""

        del label
        width, height = 64, 48
        grid = [[(24, 32, 24) for _ in range(width)] for _ in range(height)]
        # Draw 6 aisles & sample tomato ripeness dots
        for z_idx, zone_id in enumerate(self._zones):
            col = 4 + z_idx * 9
            for bay in range(min(self._bays_per_zone, 20)):
                row = 4 + bay * 2
                cid = f"{zone_id}_bay{bay:02d}_c0"
                tids = self._clusters.get(cid, ())
                ripe_any = any(
                    not self._tomatoes[t].detached and self._tomatoes[t].true_grade == "grade_a"
                    for t in tids
                )
                color = (220, 45, 45) if ripe_any else (60, 140, 60)
                if 0 <= row < height and 0 <= col < width:
                    grid[row][col] = color
        # Draw workbench bar at bottom
        for x in range(4, 60):
            grid[45][x] = (140, 110, 70)
        # Draw robot cursor in bright cyan
        if self._robot_location == "workbench":
            rx, ry = 32, 43
        elif self._robot_location in self._zones:
            z_idx = self._zones.index(self._robot_location)
            rx = 6 + z_idx * 9
            ry = 4 + min(self._robot_bay, 19) * 2
        else:
            rx, ry = 2, 43
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if 0 <= ry + dy < height and 0 <= rx + dx < width:
                    grid[ry + dy][rx + dx] = (40, 220, 240)

        rows = [
            bytes(channel for pixel in row for channel in pixel)
            for row in grid
        ]
        return encode_rgb_png(width, height, rows)

    def close(self) -> None:
        self._closed = True

    # ---- Public non-privileged primitive implementations ----

    def _prim_get_task_context(self) -> dict[str, Any]:
        spec = self._require_spec()
        return {
            "task_id": spec.task_id,
            "family": spec.family,
            "description": spec.description,
            "goal_type": spec.goal_type,
            "target_zones": list(spec.target_zones),
            "target_count": spec.target_count,
            "required_grades": list(spec.required_grades),
            "max_steps": spec.max_steps,
        }

    def _prim_get_robot_state(self) -> dict[str, Any]:
        spec = self._require_spec()
        holding = None
        if self._holding_id is not None:
            t = self._tomatoes[self._holding_id]
            holding = {
                "tomato_id": t.tomato_id,
                "estimated_ripeness": t.ripeness,
                "estimated_diameter_mm": t.diameter_mm,
                "observed_defect": t.defect or t.bruised,
            }
        return {
            "location": self._robot_location,
            "bay_index": self._robot_bay,
            "holding": holding,
            "steps_used": self._steps,
            "steps_remaining": max(0, spec.max_steps - self._steps),
        }

    def _prim_list_zones(self) -> dict[str, Any]:
        return {
            "zones": list(self._zones),
            "bays_per_zone": self._bays_per_zone,
            "workbench_id": "workbench",
        }

    def _prim_navigate_to_zone(self, zone_id: str, bay_index: int = 0) -> dict[str, Any]:
        if zone_id not in self._zones:
            return self._fail("navigate_to_zone", "unknown_zone", f"unknown zone {zone_id!r}")
        if not isinstance(bay_index, int) or not 0 <= bay_index < self._bays_per_zone:
            return self._fail("navigate_to_zone", "invalid_bay", f"bay_index out of range: {bay_index}")
        delta = 4 if self._robot_location != zone_id else 1
        delta += max(0, abs(bay_index - self._robot_bay) // 2)
        self._steps += delta
        self._robot_location = zone_id
        self._robot_bay = bay_index
        return {
            "ok": True,
            "location": self._robot_location,
            "bay_index": self._robot_bay,
            "steps_cost": delta,
        }

    def _prim_scan_zone(
        self,
        zone_id: str | None = None,
        bay_index: int | None = None,
        min_ripeness: float = 0.0,
        max_results: int = 16,
    ) -> dict[str, Any]:
        target_zone = self._robot_location if zone_id is None else zone_id
        if target_zone not in self._zones:
            return self._fail("scan_zone", "not_at_zone", "robot must navigate to a greenhouse zone before scanning")
        if self._robot_location != target_zone:
            return self._fail("scan_zone", "not_at_zone", f"robot is at {self._robot_location!r}, not {target_zone!r}")
        cap = max(1, min(int(max_results), 32))
        self._steps += 2
        candidates = [
            t
            for t in self._tomatoes.values()
            if t.zone_id == target_zone
            and not t.detached
            and t.ripeness >= float(min_ripeness)
            and (bay_index is None or abs(t.bay_index - int(bay_index)) <= 2)
        ]
        # Sort nearest to current bay, then ripest first
        candidates.sort(key=lambda t: (abs(t.bay_index - self._robot_bay), -t.ripeness))
        shown = candidates[:cap]
        for t in shown:
            if t.ripeness >= 0.80 and not t.defect:
                self._observed_ripe_ids.add(t.tomato_id)
        return {
            "ok": True,
            "zone_id": target_zone,
            "total_matching_in_view": len(candidates),
            "returned": len(shown),
            "tomatoes": [self._public_tomato_obs(t, inspected=t.cluster_id in self._inspected_clusters) for t in shown],
        }

    def _prim_inspect_cluster(
        self,
        cluster_id: str,
        viewpoint: str = "front",
    ) -> dict[str, Any]:
        if cluster_id not in self._clusters:
            return self._fail("inspect_cluster", "unknown_cluster", f"unknown cluster {cluster_id!r}")
        if viewpoint not in _VIEWPOINT_AXES:
            return self._fail("inspect_cluster", "invalid_viewpoint", f"invalid viewpoint {viewpoint!r}")
        first = self._tomatoes[self._clusters[cluster_id][0]]
        if self._robot_location != first.zone_id or abs(self._robot_bay - first.bay_index) > 2:
            return self._fail(
                "inspect_cluster",
                "out_of_reach",
                f"move near {first.zone_id} bay {first.bay_index} before inspecting cluster",
            )
        self._steps += 3
        self._inspected_clusters.add(cluster_id)
        axis = _VIEWPOINT_AXES[viewpoint]
        members = [self._tomatoes[tid] for tid in self._clusters[cluster_id] if not self._tomatoes[tid].detached]
        out_members = []
        for t in members:
            if t.ripeness >= 0.80 and not t.defect:
                self._observed_ripe_ids.add(t.tomato_id)
            occ = t.effective_occlusion(axis)
            rec_axis = list(_VIEWPOINT_AXES[t.optimal_viewpoint]) if viewpoint != "front" or occ <= 0.55 else list(_VIEWPOINT_AXES[t.optimal_viewpoint])
            out_members.append(
                {
                    **self._public_tomato_obs(t, inspected=True),
                    "viewpoint_occlusion": occ,
                    "recommended_viewpoint": t.optimal_viewpoint,
                    "recommended_approach_axis": rec_axis,
                }
            )
        return {
            "ok": True,
            "cluster_id": cluster_id,
            "viewpoint": viewpoint,
            "tomatoes": out_members,
        }

    def _prim_check_reachability(
        self,
        tomato_id: str,
        approach_axis: list[float] | None = None,
    ) -> dict[str, Any]:
        """Zero-step precheck mirroring ASPIRE's zero-tick solve_ik precondition."""

        ent = self._tomatoes.get(tomato_id)
        if ent is None or ent.detached:
            return {
                "ok": False,
                "reachable": False,
                "detail_code": "tomato_unavailable",
                "message": "tomato not found or already detached",
            }
        axis = _normalize_axis(approach_axis)
        same_zone = self._robot_location == ent.zone_id
        bay_gap = abs(self._robot_bay - ent.bay_index) if same_zone else 999
        occ = ent.effective_occlusion(axis)
        reachable = same_zone and bay_gap <= 1 and occ <= 0.55 and self._holding_id is None
        reason = "ok"
        if self._holding_id is not None:
            reason = "gripper_occupied"
        elif not same_zone or bay_gap > 1:
            reason = "out_of_reach"
        elif occ > 0.55:
            reason = "occluded_target"
        return {
            "ok": True,
            "reachable": reachable,
            "reason": reason,
            "same_zone": same_zone,
            "required_zone": ent.zone_id,
            "required_bay": ent.bay_index,
            "bay_gap": bay_gap,
            "effective_occlusion": occ,
        }

    def _prim_pick_tomato(
        self,
        tomato_id: str,
        approach_axis: list[float] | None = None,
        grip_force: float = 0.75,
    ) -> dict[str, Any]:
        ent = self._tomatoes.get(tomato_id)
        if ent is None or ent.detached:
            return self._fail("pick_tomato", "tomato_unavailable", f"tomato {tomato_id!r} unavailable")
        if self._holding_id is not None:
            return self._fail("pick_tomato", "gripper_occupied", "gripper is already holding a tomato")
        self._steps += 12
        if self._robot_location != ent.zone_id or abs(self._robot_bay - ent.bay_index) > 1:
            return self._fail(
                "pick_tomato",
                "out_of_reach",
                f"robot at ({self._robot_location}, bay {self._robot_bay}) cannot reach ({ent.zone_id}, bay {ent.bay_index})",
            )
        axis = _normalize_axis(approach_axis)
        occ = ent.effective_occlusion(axis)
        if occ > 0.55:
            return self._fail(
                "pick_tomato",
                "occluded_target",
                f"leaf occlusion {occ:.2f} > 0.55 along approach_axis={list(axis)}; inspect side viewpoint first",
            )
        force = float(grip_force)
        if force < 0.45:
            return self._fail(
                "pick_tomato",
                "grasp_slip",
                f"grip_force={force:.2f} too weak (< 0.45); fruit slipped",
            )
        if force > 1.05 and ent.ripeness >= 0.65:
            ent.bruised = True
            return self._fail(
                "pick_tomato",
                "fruit_bruised",
                f"grip_force={force:.2f} too high (> 1.05) and bruised ripe tomato",
            )
        ent.detached = True
        self._holding_id = ent.tomato_id
        return {
            "ok": True,
            "picked_tomato_id": ent.tomato_id,
            "estimated_ripeness": ent.ripeness,
            "estimated_diameter_mm": ent.diameter_mm,
            "observed_defect": ent.defect,
            "effective_occlusion": occ,
        }

    def _prim_navigate_to_workbench(self) -> dict[str, Any]:
        cost = 2 if self._robot_location == "workbench" else 6
        self._steps += cost
        self._robot_location = "workbench"
        self._robot_bay = 0
        return {"ok": True, "location": "workbench", "steps_cost": cost}

    def _prim_inspect_workbench(self) -> dict[str, Any]:
        if self._robot_location != "workbench":
            return self._fail("inspect_workbench", "not_at_workbench", "navigate_to_workbench first")
        self._steps += 1
        return {
            "ok": True,
            "bins": [
                {
                    "bin_id": bid,
                    "label": meta["label"],
                    "expected_grade": meta["expected_grade"],
                    "count": len(self._bins[bid]),
                    "capacity": meta["capacity"],
                }
                for bid, meta in _BIN_SPECS.items()
            ],
        }

    def _prim_place_in_bin(self, bin_id: str) -> dict[str, Any]:
        if self._robot_location != "workbench":
            return self._fail("place_in_bin", "not_at_workbench", "must be at sorting workbench to place")
        if self._holding_id is None:
            return self._fail("place_in_bin", "gripper_empty", "not holding any tomato")
        if bin_id not in self._bins:
            return self._fail("place_in_bin", "unknown_bin", f"unknown bin {bin_id!r}")
        if len(self._bins[bin_id]) >= _BIN_SPECS[bin_id]["capacity"]:
            return self._fail("place_in_bin", "bin_full", f"bin {bin_id!r} is full")
        self._steps += 5
        tid = self._holding_id
        self._holding_id = None
        self._bins[bin_id].append(tid)
        self._tomatoes[tid].sorted_bin = bin_id
        # Note: intentionally does NOT leak whether bin_id matches ground-truth grade
        # (mirrors real physical world where wrong sorting is a silent error until evaluation!)
        return {
            "ok": True,
            "placed_tomato_id": tid,
            "bin_id": bin_id,
            "bin_count": len(self._bins[bin_id]),
        }

    def _prim_retract_safe(self) -> dict[str, Any]:
        self._steps += 2
        return {"ok": True, "retracted": True, "location": self._robot_location}

    def _fail(self, primitive: str, detail_code: str, message: str) -> dict[str, Any]:
        self._last_failure_detail = detail_code
        self._last_failing_primitive = primitive
        return {
            "ok": False,
            "detail_code": detail_code,
            "message": message,
        }

    def _require_spec(self) -> GreenhouseTaskSpec:
        if self._task_spec is None:
            raise RuntimeError("backend.reset() must be called first")
        return self._task_spec

    @staticmethod
    def _public_tomato_obs(ent: _TomatoEntity, *, inspected: bool) -> dict[str, Any]:
        return {
            "tomato_id": ent.tomato_id,
            "zone_id": ent.zone_id,
            "bay_index": ent.bay_index,
            "cluster_id": ent.cluster_id,
            "estimated_xyz": list(ent.position_xyz),
            "estimated_ripeness": ent.ripeness,
            "estimated_diameter_mm": ent.diameter_mm,
            "observed_defect": ent.defect,
            "front_occlusion": ent.occlusion_front,
            "inspected": inspected,
        }

    def _ensure_task_solvable(
        self,
        spec: GreenhouseTaskSpec,
        rng: random.Random,
    ) -> None:
        """Ensure every seed has valid instances matching task requirements."""

        zone = spec.target_zones[0]
        target_bay = rng.randint(1, min(6, self._bays_per_zone - 1))
        cid = f"{zone}_bay{target_bay:02d}_c0"
        members = [self._tomatoes[tid] for tid in self._clusters[cid]]

        # Guarantee at least one visible Grade A, one occluded Grade A, one Grade B, one Defect
        if len(members) >= 4:
            # 0: visible grade_a
            members[0].ripeness = round(rng.uniform(0.84, 0.96), 3)
            members[0].diameter_mm = round(rng.uniform(54.0, 66.0), 1)
            members[0].defect = False
            members[0].occlusion_front = round(rng.uniform(0.10, 0.30), 3)
            members[0].optimal_viewpoint = "front"

            # 1: heavily front-occluded grade_a (clear from side_left or side_right)
            members[1].ripeness = round(rng.uniform(0.85, 0.97), 3)
            members[1].diameter_mm = round(rng.uniform(55.0, 67.0), 1)
            members[1].defect = False
            members[1].occlusion_front = round(rng.uniform(0.72, 0.92), 3)
            if rng.random() < 0.5:
                members[1].occlusion_side_left = round(rng.uniform(0.08, 0.25), 3)
                members[1].occlusion_side_right = round(rng.uniform(0.65, 0.85), 3)
                members[1].optimal_viewpoint = "side_left"
            else:
                members[1].occlusion_side_left = round(rng.uniform(0.65, 0.85), 3)
                members[1].occlusion_side_right = round(rng.uniform(0.08, 0.25), 3)
                members[1].optimal_viewpoint = "side_right"

            # 2: grade_b
            members[2].ripeness = round(rng.uniform(0.68, 0.77), 3)
            members[2].diameter_mm = round(rng.uniform(44.0, 52.0), 1)
            members[2].defect = False
            members[2].occlusion_front = round(rng.uniform(0.10, 0.30), 3)
            members[2].optimal_viewpoint = "front"

            # 3: defect/unripe
            members[3].ripeness = round(rng.uniform(0.30, 0.55), 3)
            members[3].diameter_mm = round(rng.uniform(40.0, 56.0), 1)
            members[3].defect = True
            members[3].occlusion_front = round(rng.uniform(0.10, 0.30), 3)
            members[3].optimal_viewpoint = "front"

        if spec.goal_type == "pick_occluded":
            # Make all Grade-A tomatoes in the target zone front-occluded so naive front pick fails!
            for ent in self._tomatoes.values():
                if ent.zone_id in spec.target_zones and ent.true_grade == "grade_a":
                    ent.occlusion_front = max(ent.occlusion_front, round(rng.uniform(0.70, 0.92), 3))
                    if ent.occlusion_side_left <= ent.occlusion_side_right:
                        ent.occlusion_side_left = round(rng.uniform(0.08, 0.28), 3)
                        ent.optimal_viewpoint = "side_left"
                    else:
                        ent.occlusion_side_right = round(rng.uniform(0.08, 0.28), 3)
                        ent.optimal_viewpoint = "side_right"


def _normalize_axis(axis: list[float] | None) -> tuple[float, float, float]:
    if axis is None:
        return (1.0, 0.0, 0.0)
    if len(axis) != 3:
        raise ValueError("approach_axis must be a 3-element vector")
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 1e-9:
        return (1.0, 0.0, 0.0)
    return (x / norm, y / norm, z / norm)


def build_greenhouse_task_suite() -> tuple[GreenhouseTaskSpec, ...]:
    """Return a 6-task progressive curriculum for the 1,200-tomato greenhouse + workbench."""

    return (
        GreenhouseTaskSpec(
            task_id="gh_01_locate_ripe_cluster",
            family="perception",
            description="Navigate to zone_a, scan bays efficiently, and inspect a cluster containing a Grade-A ripe tomato.",
            goal_type="locate_ripe",
            target_zones=("zone_a",),
            target_count=1,
            required_grades=("grade_a",),
            max_steps=60,
            required_capabilities=("zone_scanning",),
            prerequisites=(),
        ),
        GreenhouseTaskSpec(
            task_id="gh_02_pick_single_ripe",
            family="harvest",
            description="Locate and pick one Grade-A ripe tomato in zone_a without bruising or slipping.",
            goal_type="pick_ripe",
            target_zones=("zone_a",),
            target_count=1,
            required_grades=("grade_a",),
            max_steps=80,
            required_capabilities=("safe_ripe_pick",),
            prerequisites=("zone_scanning",),
        ),
        GreenhouseTaskSpec(
            task_id="gh_03_pick_occluded_tomato",
            family="occlusion_harvest",
            description="Pick a front-occluded Grade-A tomato in zone_b using side-viewpoint cluster inspection and angled approach.",
            goal_type="pick_occluded",
            target_zones=("zone_b",),
            target_count=1,
            required_grades=("grade_a",),
            max_steps=100,
            required_capabilities=("occluded_pick",),
            prerequisites=("safe_ripe_pick",),
        ),
        GreenhouseTaskSpec(
            task_id="gh_04_harvest_and_sort_single",
            family="sorting",
            description="Harvest one Grade-A tomato from zone_a, carry it to the sorting workbench, and place it into bin_grade_a.",
            goal_type="harvest_and_sort_one",
            target_zones=("zone_a",),
            target_count=1,
            required_grades=("grade_a",),
            max_steps=110,
            required_capabilities=("workbench_sorting",),
            prerequisites=("safe_ripe_pick",),
        ),
        GreenhouseTaskSpec(
            task_id="gh_05_multi_grade_sorting",
            family="sorting",
            description="Harvest and correctly sort 3 tomatoes covering grade_a, grade_b, and defect from zone_c onto the sorting workbench.",
            goal_type="multi_grade_sort",
            target_zones=("zone_c",),
            target_count=3,
            required_grades=("grade_a", "grade_b", "defect"),
            max_steps=220,
            required_capabilities=("multi_grade_sorting",),
            prerequisites=("workbench_sorting", "occluded_pick"),
        ),
        GreenhouseTaskSpec(
            task_id="gh_06_cluttered_batch_harvest",
            family="long_horizon",
            description="Harvest and sort 4 mixed-grade tomatoes across zone_b and zone_c with occlusion recovery under a tight step budget.",
            goal_type="batch_harvest_and_sort",
            target_zones=("zone_b", "zone_c"),
            target_count=4,
            required_grades=("grade_a", "grade_b", "defect"),
            max_steps=260,
            required_capabilities=("batch_greenhouse_harvest",),
            prerequisites=("multi_grade_sorting", "occluded_pick"),
        ),
    )


__all__ = ["MockGreenhouseBackend", "build_greenhouse_task_suite"]
