"""One deterministic 9502 initial-layout proposal from recorded native bounds.

No simulator, placement sampler, model, seed selection or native action is used.
The recipe fixes one surveyed receptacle per declared support before outcomes.
All positions are pre-snap candidates, not established support/goal evidence.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import itertools
import json
import math
from pathlib import Path, PurePosixPath
import re


INITIAL_SUPPORTS = {
    "casserole": "counter_19", "plate_1": "counter_53", "plate_2": "counter_19",
    "spoon_1": "counter_53", "spoon_2": "counter_19", "bread": "shelves_26",
    "bowl": "counter_19", "mill": "counter_53", "soap": "bench_48",
    "sponges": "table_37", "bin_1": "table_10", "bin_2": "table_32",
}
RECEPTACLE_SUFFIXES = {
    "counter_19": "|receptacle_mesh_59d4630af6aee8b19660537466b52f2c26a74c19.0000",
    "counter_53": "|kitchen_island_cabinet0007_top_receptacle_mesh.0000",
    "shelves_26": "|receptacle_mesh_7b395deb580a75ca10a361d25b5e10b1bab8464b.0001",
    "bench_48": "|receptacle_mesh_d97263f23707276962a32f4bebc880c741b15f42.0000",
    "table_37": "|receptacle_mesh_9579bcb2634795d7cd256d9c9a7819513f7727e6.0000",
    "table_10": "|receptacle_mesh_0239c03b6896e4e4fad328885cf078995c913046.0000",
    "table_32": "|receptacle_mesh_925f48efff312862677c9517a8ec0faba4909570_part_1.0000",
}
CLEARANCE_M = 0.01
SLOT_GAP_M = 0.02
DIAGNOSTIC_EDGE_M = 0.01
EVIDENCE_BASE = "benchmark/evidence/pro6000_9502_scene_survey_v1"
SURVEY_FOLDER = "outputs/pro6000_9502_scene_survey_v1"
EVIDENCE_ROLES = {"native_geometry", "completed_receipt", "owned_exit", "raw_manifest", "frozen_survey_plan"}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _vector(value, n):
    _need(isinstance(value, list) and len(value) == n
        and all(type(v) in (int, float) and math.isfinite(v) for v in value), "Finite numeric vector required")
    return [float(v) for v in value]


def native_matrix_rows(raw_columns, translation=None):
    """Decode recorded Magnum iterable columns, with an independent translation check."""
    _need(isinstance(raw_columns, list) and len(raw_columns) == 4, "Native 4x4 matrix required")
    columns = [_vector(v, 4) for v in raw_columns]
    rows = [[columns[j][i] for j in range(4)] for i in range(4)]
    _need(max(abs(rows[3][i] - (1 if i == 3 else 0)) for i in range(4)) < 1e-6,
        "Serialized matrix is not affine Magnum column vectors")
    if translation is not None:
        expected = _vector(translation, 3)
        _need(max(abs(rows[i][3]-expected[i]) for i in range(3)) < 1e-6,
            "Matrix column-vector translation differs from separate native translation")
    return rows


def _point(matrix, point):
    return [sum(matrix[i][j]*point[j] for j in range(3))+matrix[i][3] for i in range(3)]


def _inverse_point(matrix, point):
    a, b, c = (matrix[i][:3] for i in range(3))
    determinant = a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    _need(abs(determinant) > 1e-12, "Singular receptacle transform")
    adjugate = [[b[1]*c[2]-b[2]*c[1], a[2]*c[1]-a[1]*c[2], a[1]*b[2]-a[2]*b[1]],
                [b[2]*c[0]-b[0]*c[2], a[0]*c[2]-a[2]*c[0], a[2]*b[0]-a[0]*b[2]],
                [b[0]*c[1]-b[1]*c[0], a[1]*c[0]-a[0]*c[1], a[0]*b[1]-a[1]*b[0]]]
    value = [point[i]-matrix[i][3] for i in range(3)]
    return [sum(adjugate[i][j]*value[j] for j in range(3))/determinant for i in range(3)]


def _box(value):
    _need(isinstance(value, dict) and {"min", "max"} <= set(value), "Actual native numeric AABB is required")
    low, high = _vector(value["min"], 3), _vector(value["max"], 3)
    _need(all(low[i] <= high[i] for i in range(3)), "AABB min/max order differs")
    return low, high


def _bounds(points):
    return ([min(p[i] for p in points) for i in range(3)],
            [max(p[i] for p in points) for i in range(3)])


def _receptacle_geometry(rec):
    matrix = native_matrix_rows(rec["global_transform"])
    low, high = _box(rec["local_bounds"]["bounds"])
    normal_axis = min(range(3), key=lambda i: high[i]-low[i])
    normal = [matrix[i][normal_axis] for i in range(3)]
    norm = math.sqrt(sum(v*v for v in normal))
    _need(norm > 0 and abs(normal[1])/norm > .999,
        "Fixed receptacle does not have an approximately horizontal bounded surface")
    world = [_point(matrix, p) for p in itertools.product(*[(low[i], high[i]) for i in range(3)])]
    world_low, world_high = _bounds(world)
    return matrix, low, high, world_low, world_high, normal_axis


def _asset_bounds(asset):
    _need(asset["status"] == "ORIGIN_TEMPLATE_INSPECTION_COMPLETE"
        and asset["temporary_object_removed"] is True, "Complete origin inspection and cleanup required")
    _need(asset["source_config_sha256_before"] == asset["source_config_sha256_after"], "Source template changed")
    obj = asset["object_exposed"]
    matrix = native_matrix_rows(obj["transformation"], obj["translation"])
    _need(max(abs(matrix[i][j]-(1 if i == j else 0)) for i in range(3) for j in range(3)) < 1e-6,
        "Origin object root rotation is not identity; no corrective rotation is inferred")
    visual_low, visual_high = _box(obj["aabb"])
    collision_low, collision_high = _box(obj["collision_shape_aabb"])
    node_low, node_high = _box(asset["visual_node_cumulative_bb"])
    _need(max(abs(a-b) for a, b in zip(visual_low+visual_high, node_low+node_high)) < 1e-6,
        "Native object AABB differs from the recorded root cumulative visual bounds")
    return ([min(visual_low[i], collision_low[i]) for i in range(3)],
            [max(visual_high[i], collision_high[i]) for i in range(3)])


def author_initial_placements(task, survey, completed_receipt, owned_exit, evidence_links):
    """Return one pre-snap pose per requested object or reject before native launch."""
    _need(task["case_id"] == "9502" and task["native_ready"] is False and task["seed"] is None,
        "Only the unfrozen 9502 blueprint is supported")
    declared = {o["id"]: o["initial_support"] for o in task["objects"]}
    _need(declared == INITIAL_SUPPORTS and len(task["objects"]) == 12, "Fixed twelve-object initial supports changed")
    _need(isinstance(evidence_links, dict) and EVIDENCE_ROLES <= set(evidence_links), "All source raw/receipt/exit links are required")
    for role in EVIDENCE_ROLES:
        reference = evidence_links[role]
        _need(isinstance(reference, dict) and set(reference) == {"path", "sha256"}, "Malformed evidence link")
        text = reference["path"]
        _need(isinstance(text, str) and text and "\\" not in text and ":" not in text
            and not PurePosixPath(text).is_absolute() and ".." not in PurePosixPath(text).parts,
            "Evidence path must stay inside the benchmark checkout")
        _need(isinstance(reference["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", reference["sha256"]) is not None,
            "Evidence needs an exact raw-file SHA256")
    blueprint_sha = canonical_sha256(task)
    _need(survey["status"] == "SCENE_ASSET_GEOMETRY_SURVEY_COMPLETE"
        and survey["target_case_id"] == "9502" and survey["target_blueprint_sha256"] == blueprint_sha,
        "Exact completed source survey required")
    _need(completed_receipt["status"] == survey["status"] and completed_receipt["owned_process_exited"] is True
        and completed_receipt["target_blueprint_sha256"] == blueprint_sha
        and completed_receipt["plan_sha256"] == survey["plan_sha256"], "Completed receipt does not link the source survey")
    _need(owned_exit["status"] == "OWNED_SURVEY_PID_ABSENT" and owned_exit["proc_exists"] is False
        and owned_exit["pid"] == survey["pid"], "Actual matching owned-exit evidence required")
    _need(completed_receipt["raw_manifest_sha256"] == evidence_links["raw_manifest"]["sha256"], "Raw manifest link differs")
    _need(survey["world_time_before_survey"] == survey["world_time_after_survey"]
        and survey["new_task_objects_placed"] == 0 and not survey["benchmark_success_claimed"],
        "Survey must not already be a task placement/result")
    _need(all(v == 0 for v in survey["controlled_calls"].values()), "Source survey explicit calls changed")
    assets = {a["logical_object_id"]: a for a in survey["assets"]}
    _need(set(assets) == set(INITIAL_SUPPORTS) and len(survey["assets"]) == 12,
        "Each of the twelve templates must have exactly one recorded inspection")
    locations = {p["id"]: p for p in survey["locations"]}
    matrix_checks, translated_checks = 0, 0
    for loc in survey["locations"]:
        for furniture in loc["furniture"]:
            _need(furniture["exists"] is True, "Declared source furniture is missing")
            fields = furniture["exposed_native_fields"]
            native_matrix_rows(fields["transformation"], fields["translation"])
            matrix_checks += 1
            translated_checks += int(any(abs(v) > 1e-5 for v in fields["translation"]))
    _need(translated_checks > 0, "Identity matrices alone cannot disambiguate native serialization")
    boxes = {object_id: _asset_bounds(assets[object_id]) for object_id in INITIAL_SUPPORTS}
    grouped = defaultdict(list)
    for obj in task["objects"]:
        _need(obj["asset_binding_id"] == assets[obj["id"]]["asset_binding_id"], "Asset binding differs from origin survey")
        grouped[obj["initial_support"]].append(obj["id"])
    placements, details, selections = {}, {}, []
    for support, object_ids in grouped.items():
        candidates = [(f, r) for f in locations[support]["furniture"] for r in f["receptacles"]
            if r["unique_name"].endswith(RECEPTACLE_SUFFIXES[support])]
        _need(len(candidates) == 1, "One exact fixed receptacle is required; no fallback: " + support)
        furniture, rec = candidates[0]
        _need(rec["parent_object_handle"] == furniture["handle"] and rec["support_object_ids"],
            "Receptacle native parent/support binding is missing")
        matrix, local_low, local_high, world_low, world_high, normal_axis = _receptacle_geometry(rec)
        lane_axis = 0 if world_high[0]-world_low[0] >= world_high[2]-world_low[2] else 2
        cross_axis = 2 if lane_axis == 0 else 0
        total_length = sum(boxes[o][1][lane_axis]-boxes[o][0][lane_axis] for o in object_ids) + SLOT_GAP_M*(len(object_ids)-1)
        _need(total_length + 2*DIAGNOSTIC_EDGE_M <= world_high[lane_axis]-world_low[lane_axis],
            "Fixed one-lane authoring proposal lacks conservative space; no alternative slots: " + support)
        cursor = (world_low[lane_axis]+world_high[lane_axis]-total_length)/2
        for index, object_id in enumerate(object_ids):
            low, high = boxes[object_id]
            position = [0.0, world_high[1]-low[1]+CLEARANCE_M, 0.0]
            position[lane_axis] = cursor-low[lane_axis]
            position[cross_axis] = (world_low[cross_axis]+world_high[cross_axis]-low[cross_axis]-high[cross_axis])/2
            cursor += high[lane_axis]-low[lane_axis]+SLOT_GAP_M
            # Conservative 2-D authoring diagnostic in the actual receptacle frame.
            # It does not replace the official native 'on' or post-snap support rule.
            corners = [[position[0]+x, world_high[1], position[2]+z]
                       for x, z in itertools.product((low[0], high[0]), (low[2], high[2]))]
            local_corners = [_inverse_point(matrix, p) for p in corners]
            axes = [i for i in range(3) if i != normal_axis]
            _need(all(local_low[i] + DIAGNOSTIC_EDGE_M - 1e-5 <= p[i] <= local_high[i] - DIAGNOSTIC_EDGE_M + 1e-5
                for p in local_corners for i in axes),
                "Fixed footprint proposal extends outside selected receptacle diagnostic; no correction: " + object_id)
            placements[object_id] = {"object_id": object_id, "support_id": support,
                "receptacle_name": rec["unique_name"], "position": position, "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}
            details[object_id] = {"object_id": object_id, "asset_binding_id": assets[object_id]["asset_binding_id"],
                "source_template_sha256": assets[object_id]["source_config_sha256_before"],
                "actual_visual_aabb": deepcopy(assets[object_id]["object_exposed"]["aabb"]),
                "actual_collision_aabb": deepcopy(assets[object_id]["object_exposed"]["collision_shape_aabb"]),
                "conservative_union_aabb": {"min": low, "max": high},
                "source_default_native_translation": assets[object_id]["object_exposed"]["translation"],
                "slot_index": index, "slot_lane_world_axis": "XYZ"[lane_axis],
                "initial_root_y_formula": "receptacle_world_bounds_max_y - union_native_local_min_y + 0.01",
                "pre_snap_union_bottom_world_y": position[1]+low[1],
                "receptacle_world_bounds_max_y": world_high[1], "clearance_m": CLEARANCE_M,
                "conservative_2d_footprint_diagnostic_pass": True,
                "actual_released_support_or_inside_proven": False}
        selections.append({"support_id": support, "furniture_handle": furniture["handle"],
            "receptacle_name": rec["unique_name"], "survey_support_object_ids": rec["support_object_ids"],
            "support_ids_are_evidence_only_resolve_fresh_at_probe": True,
            "source_serialized_global_transform_columns": rec["global_transform"],
            "global_transform_row_major": matrix, "source_local_bounds": rec["local_bounds"]["bounds"],
            "world_bounds_envelope": {"min": world_low, "max": world_high},
            "normal_local_axis": normal_axis, "object_order": object_ids,
            "slot_gap_m": SLOT_GAP_M, "diagnostic_edge_m": DIAGNOSTIC_EDGE_M,
            "fixed_one_lane_required_length_m": total_length})
    ordered = [o["id"] for o in task["objects"]]
    return {"schema_version": 1, "kind": "household_state_bench.initial_placement_candidate",
        "status": "CANDIDATE_REQUIRES_INDEPENDENT_REVIEW_AND_SINGLE_ATTEMPT_FREEZE", "case_id": "9502",
        "target_blueprint_sha256": blueprint_sha, "native_ready": False, "seed": None,
        "survey_plan_sha256": survey["plan_sha256"], "survey_seed_already_consumed": survey["seed"],
        "survey_evidence": deepcopy(evidence_links),
        "placements": [placements[o] for o in ordered], "placement_evidence": [details[o] for o in ordered],
        "selected_receptacles": selections,
        "matrix_serialization_evidence": {"source": "Magnum Matrix4 iterable columns",
            "decode": "transpose once to row-major before multiplication",
            "furniture_matrices_checked_against_separate_translation": matrix_checks,
            "nonzero_translation_disambiguation_checks": translated_checks,
            "movable_default_root_matrices_checked": 12,
            "default_root_rotations_identity": True,
            "visual_node_bb_matches_recorded_object_local_aabb": True},
        "planned_probe": {"environment_initializations": 1, "object_instantiations": 12,
            "declared_world_pose_assignments_per_object": 1, "snap_down_calls_per_object": 1,
            "snap_down_max_collision_depth": 0.01, "snap_down_dbv": None, "snap_down_ignore_obj_ids": None,
            "stop_on_first_false_or_integrity_failure": True, "alternate_poses_surfaces_templates_or_seeds": 0,
            "environment_steps": 0, "motor_commands": 0, "model_generations": 0,
            "optimizer_steps": 0, "automatic_retries": 0},
        "post_snap_support_reach_inside_or_task_success_claimed": False,
        "geometry_scale_COM_and_native_on_predicate_unchanged": True,
        "limits": ["Only one explicit initial pose per object; this is not a post-snap result or full task episode",
            "Receptacle bounds and collision AABB fit are conservative authoring diagnostics, not extra official on predicates",
            "The recorded bench receptacle has vertical extent; its envelope top is a safe pre-snap height, not an asserted flat contact plane",
            "Fresh native IDs, exact receptacle and origin AABBs must be checked in the new probe before this pose is used",
            "The original native snap_down alone determines its one attempted support placement; no correction or alternative is allowed"]}


def candidate_from_preserved_survey(repository_root):
    """Read the canonical preserved survey subset and link its actual raw bytes.

    This checks only the five records needed to author this new candidate. The
    prior complete archive/32-payload audit is reused, not repeated or replaced.
    The returned proposal is not written, frozen or executed here.
    """
    root = Path(repository_root)
    paths = {
        "native_geometry": EVIDENCE_BASE + "/" + SURVEY_FOLDER + "/native_geometry.json",
        "raw_manifest": EVIDENCE_BASE + "/" + SURVEY_FOLDER + "/raw_manifest.json",
        "completed_receipt": EVIDENCE_BASE + "/outputs/operator_records/completed_survey_receipt.json",
        "owned_exit": EVIDENCE_BASE + "/outputs/operator_records/owned_exit.json",
        "frozen_survey_plan": EVIDENCE_BASE + "/outputs/operator_records/frozen_survey_plan.json",
    }
    content, links = {}, {}
    for role, path in paths.items():
        payload = (root / path).read_bytes()
        content[role] = json.loads(payload)
        links[role] = {"path": path, "sha256": hashlib.sha256(payload).hexdigest()}
    evidence_manifest = json.loads((root / EVIDENCE_BASE / "EVIDENCE_MANIFEST.json").read_bytes())
    expected = {row["path"]: row["sha256"] for row in evidence_manifest["files"]}
    for role, reference in links.items():
        original_path = reference["path"][len(EVIDENCE_BASE)+1:]
        _need(expected[original_path] == reference["sha256"], "Preserved evidence link changed: " + role)
    raw_manifest = {row["path"]: row["sha256"] for row in content["raw_manifest"]["files"]}
    _need(raw_manifest["native_geometry.json"] == links["native_geometry"]["sha256"], "Raw native geometry differs from its manifest")
    _need(content["native_geometry"]["plan_sha256"] == links["frozen_survey_plan"]["sha256"], "Recorded survey plan bytes differ")
    tasks = json.loads((root / "benchmark/definitions/private_tasks.json").read_bytes())
    task = next(t for t in tasks if t["case_id"] == "9502")
    candidate = author_initial_placements(task, content["native_geometry"], content["completed_receipt"], content["owned_exit"], links)
    candidate["source_survey_evidence_archive_sha256"] = "5a7fac07f42f4c34ac360d123400455da019792e14b7c412603a5285fa837778"
    candidate["source_survey_archive_transport_and_full_audit_reused_not_repeated"] = True
    candidate["authoring_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return candidate
