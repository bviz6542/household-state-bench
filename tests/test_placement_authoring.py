from copy import deepcopy
import json
from pathlib import Path
import unittest

from household_state_bench.placement_authoring import (
    CLEARANCE_M, EVIDENCE_ROLES, INITIAL_SUPPORTS, RECEPTACLE_SUFFIXES,
    author_initial_placements, canonical_sha256, native_matrix_rows,
)


def columns(rows):
    return [[rows[i][j] for i in range(4)] for j in range(4)]


def matrix(translation):
    x, y, z = translation
    return columns([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])


def fixture():
    root = Path(__file__).resolve().parents[1]
    task = next(t for t in json.loads((root / "benchmark/definitions/private_tasks.json").read_text(encoding="utf-8")) if t["case_id"] == "9502")
    locations = []
    for index, row in enumerate(task["destinations"]):
        translation = [index+1.0, .5, 2.0]
        furniture = {"handle": row["handles"][0], "exists": True,
            "exposed_native_fields": {"transformation": matrix(translation), "translation": translation},
            "receptacles": []}
        if row["id"] in RECEPTACLE_SUFFIXES:
            low, high, transform = [-1, 0, -1], [1, 0, 1], matrix(translation)
            if row["id"] == "counter_53":
                low, high = [-1, -1, .9], [1, 1, .9]
                transform = columns([[1, 0, 0, translation[0]], [0, 0, 1, translation[1]],
                                     [0, -1, 0, translation[2]], [0, 0, 0, 1]])
            furniture["receptacles"] = [{"unique_name": furniture["handle"]+RECEPTACLE_SUFFIXES[row["id"]],
                "parent_object_handle": furniture["handle"], "support_object_ids": [index+100],
                "global_transform": transform, "local_bounds": {"bounds": {"min": low, "max": high}}}]
        locations.append({"id": row["id"], "furniture": [furniture]})
    box = {"min": [-.01, -.02, -.03], "max": [.01, .02, .03]}
    collision = {"min": [-.011, -.022, -.031], "max": [.011, .022, .031]}
    assets = [{"logical_object_id": o["id"], "asset_binding_id": o["asset_binding_id"],
        "status": "ORIGIN_TEMPLATE_INSPECTION_COMPLETE", "temporary_object_removed": True,
        "source_config_sha256_before": "f"*64, "source_config_sha256_after": "f"*64,
        "object_exposed": {"transformation": matrix([0, .1, 0]), "translation": [0, .1, 0],
            "aabb": deepcopy(box), "collision_shape_aabb": deepcopy(collision)},
        "visual_node_cumulative_bb": deepcopy(box)} for o in task["objects"]]
    survey = {"status": "SCENE_ASSET_GEOMETRY_SURVEY_COMPLETE", "target_case_id": "9502",
        "target_blueprint_sha256": canonical_sha256(task), "plan_sha256": "a"*64, "pid": 123,
        "world_time_before_survey": 0, "world_time_after_survey": 0,
        "new_task_objects_placed": 0, "benchmark_success_claimed": False, "seed": 777,
        "controlled_calls": {"environment_steps": 0, "snap_down": 0, "model_generations": 0},
        "assets": assets, "locations": locations}
    completed = {"status": survey["status"], "owned_process_exited": True,
        "target_blueprint_sha256": survey["target_blueprint_sha256"],
        "plan_sha256": survey["plan_sha256"], "raw_manifest_sha256": "b"*64}
    owned_exit = {"status": "OWNED_SURVEY_PID_ABSENT", "proc_exists": False, "pid": 123}
    links = {r: {"path": "benchmark/evidence/synthetic/"+r+".json", "sha256": "b"*64} for r in EVIDENCE_ROLES}
    return task, survey, completed, owned_exit, links


class PlacementAuthoringTests(unittest.TestCase):
    def test_matrix_columns_checked_against_separate_translation(self):
        decoded = native_matrix_rows(matrix([1, 2, 3]), [1, 2, 3])
        self.assertEqual([decoded[i][3] for i in range(3)], [1, 2, 3])
        with self.assertRaises(ValueError):
            native_matrix_rows(decoded, [1, 2, 3])
        with self.assertRaises(ValueError):
            native_matrix_rows(matrix([1, 2, 3]), [3, 2, 1])

    def test_deterministic_twelve_pre_snap_poses_no_seed_or_success(self):
        args = fixture()
        result = author_initial_placements(*args)
        self.assertEqual(result, author_initial_placements(*deepcopy(args)))
        self.assertEqual(len(result["placements"]), 12)
        self.assertIsNone(result["seed"])
        self.assertFalse(result["native_ready"])
        self.assertFalse(result["post_snap_support_reach_inside_or_task_success_claimed"])
        self.assertEqual(result["planned_probe"]["snap_down_calls_per_object"], 1)
        for row, evidence in zip(result["placements"], result["placement_evidence"]):
            self.assertEqual(row["rotation_xyzw"], [0, 0, 0, 1])
            self.assertEqual(row["support_id"], INITIAL_SUPPORTS[row["object_id"]])
            self.assertAlmostEqual(evidence["pre_snap_union_bottom_world_y"]-evidence["receptacle_world_bounds_max_y"], CLEARANCE_M)

    def test_rotated_local_z_plane_is_world_up_for_counter(self):
        result = author_initial_placements(*fixture())
        rec = next(r for r in result["selected_receptacles"] if r["support_id"] == "counter_53")
        self.assertEqual(rec["normal_local_axis"], 2)
        evidence = next(r for r in result["placement_evidence"] if r["object_id"] == "plate_1")
        self.assertAlmostEqual(evidence["receptacle_world_bounds_max_y"], 1.4)

    def test_actual_owned_exit_and_exact_blueprint_links_required(self):
        for which, key, value in ((3, "pid", 124), (3, "proc_exists", True),
            (2, "target_blueprint_sha256", "0"*64), (2, "raw_manifest_sha256", "0"*64),
            (1, "world_time_after_survey", 1)):
            args = list(fixture())
            args[which][key] = value
            with self.assertRaises(ValueError):
                author_initial_placements(*args)

    def test_no_fallback_receptacle_after_fixed_name_missing(self):
        args = list(fixture())
        loc = next(x for x in args[1]["locations"] if x["id"] == "shelves_26")
        loc["furniture"][0]["receptacles"][0]["unique_name"] = "alternative_deeper_surface"
        with self.assertRaisesRegex(ValueError, "no fallback"):
            author_initial_placements(*args)

    def test_insufficient_space_or_missing_collision_box_rejects_before_launch(self):
        args = list(fixture())
        rec = next(x for x in args[1]["locations"] if x["id"] == "counter_19")["furniture"][0]["receptacles"][0]
        rec["local_bounds"]["bounds"] = {"min": [-.01, 0, -.01], "max": [.01, 0, .01]}
        with self.assertRaisesRegex(ValueError, "no alternative slots"):
            author_initial_placements(*args)
        args = list(fixture())
        args[1]["assets"][0]["object_exposed"]["collision_shape_aabb"] = {"available": False}
        with self.assertRaisesRegex(ValueError, "Actual native numeric AABB"):
            author_initial_placements(*args)

    def test_native_rotation_nonfinite_geometry_and_source_binding_changes_rejected(self):
        for mutate in (
            lambda a: a[0]["objects"][0].update(initial_support="other"),
            lambda a: a[1]["assets"][0].update(asset_binding_id="other"),
            lambda a: a[1]["assets"][0]["object_exposed"]["aabb"]["min"].__setitem__(0, float("nan")),
            lambda a: a[1]["assets"][0]["object_exposed"]["transformation"][0].__setitem__(0, 0),
            lambda a: a[4]["raw_manifest"].update(path="../outside.json"),
        ):
            args = list(fixture())
            mutate(args)
            with self.assertRaises(ValueError):
                author_initial_placements(*args)

    def test_one_lane_union_footprints_do_not_overlap_in_initial_proposal(self):
        result = author_initial_placements(*fixture())
        positions = {r["object_id"]: r["position"] for r in result["placements"]}
        evidence = {r["object_id"]: r for r in result["placement_evidence"]}
        for rec in result["selected_receptacles"]:
            ids = rec["object_order"]
            if len(ids) < 2:
                continue
            axis = 0 if evidence[ids[0]]["slot_lane_world_axis"] == "X" else 2
            for before, after in zip(ids, ids[1:]):
                upper = positions[before][axis]+evidence[before]["conservative_union_aabb"]["max"][axis]
                lower = positions[after][axis]+evidence[after]["conservative_union_aabb"]["min"][axis]
                self.assertAlmostEqual(lower-upper, .02)


if __name__ == "__main__":
    unittest.main()
