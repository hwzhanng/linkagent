"""Tests for large-scale Greenhouse mock simulator, keyframes, and Isaac RPC bridge."""

from __future__ import annotations

import sys
import unittest

from module.sim import (
    IsaacBridgeTimeoutError,
    IsaacSimBridgeBackend,
    MockGreenhouseBackend,
    build_greenhouse_task_suite,
)


class GreenhouseSimTests(unittest.TestCase):
    def test_large_greenhouse_seed_determinism_and_diversity(self) -> None:
        suite = build_greenhouse_task_suite()
        task = suite[0]
        backend = MockGreenhouseBackend()
        info = backend.reset(task, seed=51)
        self.assertEqual(120, info["total_plants"])
        fp51_a = backend.scene_signature()

        backend.reset(task, seed=51)
        fp51_b = backend.scene_signature()
        self.assertEqual(fp51_a, fp51_b)

        backend.reset(task, seed=52)
        fp52 = backend.scene_signature()
        self.assertNotEqual(fp51_a, fp52)

        png = backend.capture_keyframe("overview")
        assert png is not None
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        backend.close()

    def test_occlusion_bruising_and_silent_wrong_bin_failure_modes(self) -> None:
        suite = {t.task_id: t for t in build_greenhouse_task_suite()}
        backend = MockGreenhouseBackend()

        # Occluded task: front approach fails, side viewpoint succeeds
        backend.reset(suite["gh_03_pick_occluded_tomato"], seed=51)
        prims = backend.public_primitives()
        prims["navigate_to_zone"]("zone_b", bay_index=2)
        scan = prims["scan_zone"]("zone_b", min_ripeness=0.80, max_results=20)
        target = next(
            t
            for t in scan["tomatoes"]
            if not t["observed_defect"] and t["estimated_diameter_mm"] >= 50.0
        )
        prims["navigate_to_zone"]("zone_b", bay_index=target["bay_index"])
        # Naive front pick hits leaf occlusion
        bad_pick = prims["pick_tomato"](target["tomato_id"], grip_force=0.75)
        self.assertFalse(bad_pick["ok"])
        self.assertEqual("occluded_target", bad_pick["detail_code"])

        # Side inspection reveals clear axis
        inspected = prims["inspect_cluster"](target["cluster_id"], viewpoint="side_left")
        info = next(t for t in inspected["tomatoes"] if t["tomato_id"] == target["tomato_id"])
        check = prims["check_reachability"](
            target["tomato_id"], approach_axis=info["recommended_approach_axis"]
        )
        self.assertTrue(check["reachable"])
        good_pick = prims["pick_tomato"](
            target["tomato_id"],
            approach_axis=info["recommended_approach_axis"],
            grip_force=0.75,
        )
        self.assertTrue(good_pick["ok"])
        oracle = backend.evaluate_oracle()
        self.assertTrue(oracle["task_success"])

        # Silent sorting misfit: placing grade_a into bin_defect succeeds mechanically
        # but Oracle catches wrong_sorting_bin
        backend.reset(suite["gh_04_harvest_and_sort_single"], seed=51)
        prims = backend.public_primitives()
        prims["navigate_to_zone"]("zone_a", bay_index=2)
        scan = prims["scan_zone"]("zone_a", min_ripeness=0.80, max_results=20)
        t_a = next(
            t
            for t in scan["tomatoes"]
            if not t["observed_defect"]
            and t["estimated_diameter_mm"] >= 50.0
            and t["front_occlusion"] <= 0.55
        )
        prims["navigate_to_zone"]("zone_a", bay_index=t_a["bay_index"])
        self.assertTrue(prims["pick_tomato"](t_a["tomato_id"], grip_force=0.75)["ok"])
        prims["navigate_to_workbench"]()
        placed = prims["place_in_bin"]("bin_defect")
        self.assertTrue(placed["ok"])
        oracle_wrong = backend.evaluate_oracle()
        self.assertFalse(oracle_wrong["task_success"])
        self.assertEqual("wrong_sorting_bin", oracle_wrong["detail_code"])
        backend.close()

    def test_isaac_subprocess_bridge_round_trip_fresh_process_per_episode(self) -> None:
        suite = build_greenhouse_task_suite()
        bridge = IsaacSimBridgeBackend(
            [sys.executable, "-m", "module.sim.isaac_worker_template"],
            fresh_process_per_episode=True,
        )
        try:
            info = bridge.reset(suite[0], seed=55)
            self.assertEqual(120, info["total_plants"])
            fp = bridge.scene_signature()
            self.assertEqual(16, len(fp))
            prims = bridge.public_primitives()
            nav = prims["navigate_to_zone"]("zone_a", bay_index=1)
            self.assertTrue(nav["ok"])
            self.assertGreater(bridge.steps_used(), 0)
            png = bridge.capture_keyframe("bridge_test")
            assert png is not None
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            oracle = bridge.evaluate_oracle()
            self.assertIn("task_success", oracle)
        finally:
            bridge.close()

    def test_isaac_bridge_kills_hung_worker_on_timeout(self) -> None:
        suite = build_greenhouse_task_suite()
        # Simulate a hung Isaac Sim worker that never responds on stdout
        bridge = IsaacSimBridgeBackend(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            fresh_process_per_episode=True,
            request_timeout_s=0.25,
        )
        try:
            with self.assertRaises(IsaacBridgeTimeoutError):
                bridge.reset(suite[0], seed=51)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
