"""Independently check v5 scripted-reference JSON evidence; do not decode video.

The stir records are sparse native samples, not a per-frame pose trace. A PASS
therefore means that the saved qualified timer, boundaries and measured samples
agree. Full video decoding and visual readability need separate review.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path


INGREDIENTS = ("tomato_a", "tomato_b", "potato", "carrot", "onion")
SETTINGS = ("plate_1", "plate_2", "spoon_1", "spoon_2", "napkin_1", "napkin_2", "bread_side")
DINING = SETTINGS + ("meal_pot",)
OBJECTS = INGREDIENTS + DINING
TOL = 1e-6


def need(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    need(type(value) in (int, float) and math.isfinite(value), "Expected a finite number")
    return float(value)


def integer(value):
    need(type(value) is int and value >= 0, "Expected a nonnegative integer")
    return value


def close(left, right, tolerance=TOL):
    return abs(number(left) - number(right)) <= tolerance


def exact_list(value, expected):
    return isinstance(value, list) and Counter(value) == Counter(expected)


def true_map(value, keys):
    return isinstance(value, dict) and set(value) == set(keys) and all(v is True for v in value.values())


def vector(value):
    need(isinstance(value, list) and len(value) == 3, "Expected a three-vector")
    return [number(v) for v in value]


def distance(left, right):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vector(left), vector(right))))


def measured_hand_errors(audit):
    hands, targets, errors = (audit[k] for k in
                             ("actual_hand_world", "target_hand_world", "hand_target_distances_m"))
    need(all(isinstance(v, list) and len(v) == 2 for v in (hands, targets, errors)),
         "Expected two actual hands, targets and measured errors")
    measured = [distance(hands[i], targets[i]) for i in (0, 1)]
    need(all(close(measured[i], errors[i]) and 0 <= number(errors[i]) < .08 for i in (0, 1)),
         "Actual hand-to-target errors disagree or exceed 0.08 m")
    return measured


def audit(directory):
    directory = Path(directory)
    checks, errors, metrics = {}, {}, {}

    def check(name, function):
        try:
            function()
            checks[name] = True
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
            checks[name] = False
            errors[name] = str(error)

    required = ("result.json", "events.json", "terminal_native_evidence.json", "owned_cleanup.json",
                "initial_ingredient_clearance.json", "stirring_audit.json", "execution_freeze.json",
                "ingredient_membership.json", "frame_metadata.jsonl")
    data = {}
    for name in required:
        try:
            raw = (directory / name).read_text(encoding="utf-8")
            data[name] = ([json.loads(line) for line in raw.splitlines()] if name.endswith(".jsonl")
                          else json.loads(raw))
        except (OSError, ValueError) as error:
            errors[name] = str(error)
    report = dict(
        status="FAIL", validation_scope="INDEPENDENT_V5_JSON_EVIDENCE_ONLY",
        native_reference_only=True, model_requests=None, training_steps=None,
        checks=checks, errors=errors, metrics=metrics,
        unverified={
            "encoded_video_decode": "NOT_RUN_SEPARATE_REQUIRED",
            "every_native_frame_stir_motion": "NOT_AVAILABLE_SPARSE_2_SECOND_AUDIT_RECORDS",
            "camera_visibility_and_readability": "NOT_TESTED_BY_JSON",
            "physical_contact_heat_and_fluid": "NOT_SIMULATED",
            "current_remote_pid_and_kernel_lock": "NOT_QUERIED_CPU_FILE_CHECK_ONLY",
        })
    if len(data) != len(required):
        checks["all_required_evidence_readable"] = False
        report["check_count"] = len(checks)
        return report
    checks["all_required_evidence_readable"] = True
    result, events, terminal, cleanup, clearance, stirring, freeze, members, frames = (
        data[name] for name in required)
    workflow = result.get("workflow", {})
    ids = terminal.get("native_object_ids", {})

    def scope():
        need(result["scenario_id"] == freeze["scenario"] == stirring["scenario_id"] == "dinner_preparation_v5",
             "Scenario must explicitly be v5")
        need(result["mode"] == "scripted_kinematic_native_reference_not_VLM_or_RL"
             and freeze["implementation"] == "scripted_kinematic_native_reference"
             and freeze["robot_controller"] == "scripted_reference" and freeze["setup_only"] is False,
             "This verifier accepts a full scripted reference, not a model or setup-only run")
        need(integer(freeze["model_requests"]) == integer(stirring["model_requests"]) == 0
             and integer(freeze["training_steps"]) == 0, "Model/training counters must explicitly be zero")
        need(result["gpu"] == "physical_0" and integer(freeze["physical_gpu"]) == 0,
             "Execution must explicitly use physical GPU 0")
        report.update(model_requests=0, training_steps=0, seed=integer(freeze["seed"]))

    def native_ids():
        need(set(ids) == set(OBJECTS), "Native object bindings are incomplete or unexpected")
        values = [integer(ids[k]) for k in OBJECTS]
        need(len(set(values)) == len(values), "Native object IDs are not unique")
        need(set(result["objects"]) == set(OBJECTS) and all(
            result["objects"][k]["native_id"] == ids[k] for k in OBJECTS), "Result bindings disagree")
        need(integer(result["ladle_native_id"]) == integer(stirring["ladle_native_id"])
             and result["ladle_native_id"] not in values, "Ladle identity is missing or aliases a task object")

    def prepared():
        need(exact_list(result["ingredient_ids"], INGREDIENTS), "Expected exactly five named foods")
        for field in ("washed", "chopped", "added"):
            need(exact_list(workflow[field], INGREDIENTS), "Workflow " + field + " must contain all five foods once")
        need(exact_list(terminal["washed_ids"], INGREDIENTS) and exact_list(terminal["added_ids"], INGREDIENTS),
             "Current native wash/membership evidence is incomplete")
        for event in ("wash_finished", "chop_finished"):
            need(exact_list([e["object_id"] for e in events if e["type"] == event], INGREDIENTS),
                 event + " must occur once per food")
        added = [e["object_id"] for e in events if e["type"] == "transport_finished"
                 and e.get("actor") == "human" and e.get("destination") == "pot" and e.get("succeeded") is True]
        need(exact_list(added, INGREDIENTS), "Missing successful human food-to-pot transports")

    def membership():
        need(set(members) == set(INGREDIENTS), "Pot membership must have exactly five foods")
        for key in INGREDIENTS:
            evidence = members[key]
            need(evidence["native_id"] == ids[key] and evidence["pot_native_id"] == ids["meal_pot"]
                 and evidence["actual_release_at_pot"] is True, "Food or pot identity/release mismatch: " + key)
            vector(evidence["position_before_hiding"])
            releases = [e for e in events if e["type"] == "native_release" and e.get("object_id") == key
                        and e.get("destination") == "pot"]
            need(len(releases) == 1 and releases[0]["actor_uid"] == 1
                 and releases[0]["native_id"] == ids[key], "Missing same-ID native release: " + key)

    def terminal_state():
        need(result["status"] == "complete" and result["success"] is True
             and workflow["success"] is True and workflow["semantic_complete"] is True
             and terminal["observed"] is True, "Full native task is not complete")
        need(true_map(terminal["dining_support"], DINING) and true_map(terminal["dining_unheld"], DINING)
             and result["final_native_on_dining_table"] == terminal["dining_support"],
             "Seven settings and the same unheld pot must currently be supported on the dining table")
        need(all(workflow["locations"][k] == "pot" for k in INGREDIENTS)
             and all(workflow["locations"][k] == "dining_table" for k in DINING)
             and workflow["meal_ready"] is True and workflow["meal_served"] is True,
             "Terminal workflow locations/readiness disagree")

    def pot_delivery():
        need(terminal["same_pot_id_verified"] is True and terminal["pot_carried_by_robot"] is True
             and result["pot_carried_by_spot"] is True
             and result["same_cooking_and_serving_pot_native_id"] == ids["meal_pot"],
             "The cooked pot identity or robot delivery is not verified")
        pot_events = [(i, e) for i, e in enumerate(events) if e["type"] in ("native_grasp", "native_release")
                      and e.get("object_id") == "meal_pot"]
        need(len(pot_events) == 2, "Expected one actual robot pot grasp and release")
        first, last = [e for _, e in pot_events]
        need(first["type"] == "native_grasp" and last["type"] == "native_release"
             and all(e["actor_uid"] == 0 and e["native_id"] == ids["meal_pot"] for e in (first, last))
             and last["destination"] == "dining_table" and integer(first["tick"]) < integer(last["tick"]),
             "Same native pot was not carried and released by Spot")
        deliveries = [e for e in events if e["type"] == "transport_finished" and e.get("object_id") == "meal_pot"]
        need(len(deliveries) == 1 and deliveries[0]["actor"] == "robot"
             and deliveries[0]["destination"] == "dining_table" and deliveries[0]["succeeded"] is True,
             "Missing successful pot delivery acknowledgement")
        need(result["native_grasps_and_releases"] == [e for e in events if e["type"].startswith("native_")],
             "Result native event copy disagrees with the event log")

    def free_hands_and_closed_containers():
        need(true_map(terminal["hands_free"], ("robot", "human")) and result["both_actors_empty_handed"] is True,
             "Actors must finish empty handed")
        need(true_map(terminal["containers_closed"], ("fridge", "storage"))
             and result["source_containers_closed"] == terminal["containers_closed"], "Source containers remain open")
        need(terminal["native_jobs_empty"] is True and terminal["container_claims_empty"] is True
             and workflow["pending_transports"] == [], "Native jobs/transports/container claims remain active")

    def initial_clearance():
        pairs = clearance["pairs"]
        need(clearance["conservative_world_aabb"] is True and len(pairs) == 10,
             "Expected ten conservative native AABB clearance pairs")
        expected = {frozenset(pair) for pair in combinations(INGREDIENTS, 2)}
        actual = [frozenset((p["left"], p["right"])) for p in pairs]
        need(set(actual) == expected and len(set(actual)) == 10, "Clearance pairs are missing or duplicated")
        need(all(p["separated"] is True and number(p["axis_aligned_gap_m"]) >= .003 for p in pairs),
             "Initial native food AABBs overlap or have less than 3 mm clearance")
        metrics["minimum_initial_food_clearance_m"] = min(p["axis_aligned_gap_m"] for p in pairs)

    def cooking_timer():
        need(close(freeze["timings"]["cook"], 25.) and close(freeze["timings"]["control_dt"], .1)
             and close(workflow["cook_elapsed_seconds"], 25.), "Expected 25 qualified cook seconds at 0.1 s control")
        starts = [e for e in events if e["type"] == "cooking_started"]
        ready = [e for e in events if e["type"] == "meal_ready"]
        need(len(starts) == len(ready) == 1 and not any(e["type"] == "cooking_cancelled" for e in events),
             "Expected one uninterrupted cooking stage and one readiness event")
        start, end = starts[0], ready[0]
        need(close(start["duration_seconds"], 25.) and start["actor"] == "human"
             and start["visual"] == "right_hand_ladle_stir_pose"
             and end["object_id"] == "meal_pot" and exact_list(end["ingredients"], INGREDIENTS),
             "Cooking events do not declare human stirring of all five foods")
        start_t, end_t = number(start["time_seconds"]), number(end["time_seconds"])
        blocked = [number(e["time_seconds"]) for e in events if e["type"] == "cooking_blocked"]
        need(all(start_t <= t < end_t for t in blocked), "Cooking blocked events fall outside the cooking stage")
        qualified_start = max([start_t] + blocked)
        need(close(end_t - qualified_start, 25.), "Last blocked/reset-to-readiness workflow interval is not 25 seconds")
        stove = result["cooking_stove_checks"]
        need(len(stove) == 2 and [e["event"] for e in stove] == ["cooking_started", "meal_ready"]
             and all(e["on_stove"] is True and e["native_id"] == ids["meal_pot"] for e in stove),
             "The same pot must be natively on the stove at both cooking boundaries")
        metrics.update(qualified_workflow_cook_seconds=workflow["cook_elapsed_seconds"],
                       workflow_cooking_stage_seconds=end_t-start_t, initial_cooking_blocked_events=len(blocked))

    def stir_samples():
        records = stirring["records"]
        need(records == result["stirring"] and len(records) >= 14, "Missing or inconsistent stir boundary/working records")
        need([r["boundary"] for r in records].count("started") == 1
             and records[0]["boundary"] == "started" and records[-1]["boundary"] == "finished"
             and all(r["boundary"] == "working" for r in records[1:-1]), "Unexpected stir boundary sequence")
        times = [number(r["native_time_seconds"]) for r in records]
        need(all(a < b and b-a <= 2.1+TOL for a, b in zip(times, times[1:])),
             "Sparse working samples must be monotone and no more than 2.1 seconds apart")
        need(close(times[-1]-times[0], 25.), "Native stir boundary interval must be 25 seconds")
        ready_t = next(e["time_seconds"] for e in events if e["type"] == "meal_ready")
        need(close(times[-1], ready_t), "Native stir finish and workflow readiness clocks disagree")
        sample_errors, deltas, grip_distances = [], [], []
        for i, record in enumerate(records):
            sample = record["audit"]
            need(sample["mode"] == "right_hand_ladle_stir_v5" and sample["human_uid"] == 1
                 and sample["ladle_native_id"] == result["ladle_native_id"] and sample["visual_only"] is True
                 and sample["static_pose"] is False and sample["physical_contact_simulated"] is False
                 and sample["fluid_simulated"] is False and sample["native_clock_matches_sample"] is True
                 and close(sample["native_time_seconds"], times[i]), "Stir sample identity/clock/scope mismatch")
            errors_here = measured_hand_errors(sample)
            vector(sample["bowl_world"]); vector(sample["bowl_target_world"])
            grip = number(sample["right_hand_grip_distance_m"])
            delta = number(sample["right_hand_delta_m"])
            dt = number(sample["motion_sample_dt_seconds"])
            need(grip >= 0 and delta >= 0 and dt >= 0, "Negative measured stir distances/interval")
            if i == 0:
                # Native snap precedes the first pose application at the same instant.
                # Its transient bowl/grip and dt=0 are not credited as valid cooking.
                need(close(dt, 0.) and close(delta, 0.) and sample["stir_motion_valid"] is False
                     and sample["ladle_grasped"] is True and sample["human_at_stove"] is True,
                     "Initial stir record must explicitly be the uncredited zero-dt native snap")
                continue
            need(all(sample[key] is True for key in
                     ("ladle_grasped", "bowl_inside_pot", "human_at_stove", "stir_motion_valid")),
                 "Native stir working/finished sample lacks actual grasp/inside/stove/motion evidence")
            need(grip < .025 and delta > 1e-5 and 0 < dt <= .5, "Invalid native grip, measured hand movement or sample interval")
            heights = sample["bowl_local_height_range_m"]
            need(isinstance(heights, list) and len(heights) == 2
                 and 0 <= number(sample["bowl_radial_extent_m"]) <= .135+TOL
                 and -.106-TOL <= number(heights[0]) <= number(heights[1]) <= .122+TOL,
                 "Actual ladle bowl bounds are outside the declared pot interior")
            if record["boundary"] == "working":
                tick = integer(record["tick"])
                need(tick % 20 == 0 and tick < len(frames)
                     and frames[tick]["tick"] == tick and close(frames[tick]["native_time_seconds"], times[i]),
                     "Working audit is not bound to its recorded native frame")
            sample_errors.extend(errors_here); deltas.append(delta); grip_distances.append(grip)
        metrics.update(native_stir_boundary_seconds=times[-1]-times[0], working_stir_samples=len(records)-2,
                       validated_working_and_finished_samples=len(records)-1,
                       maximum_sampled_stir_hand_target_error_m=max(sample_errors),
                       maximum_sampled_ladle_grip_error_m=max(grip_distances),
                       minimum_sampled_right_hand_movement_m=min(deltas),
                       maximum_stir_audit_spacing_seconds=max(b-a for a, b in zip(times, times[1:])),
                       initial_zero_dt_stir_sample_credited_as_work=False)

    def chopping():
        poses = [p for p in result["human_poses"] if p["mode"] == "left_food_raised_right_knife_v5"]
        expected = [result["objects"][k]["handle"] for k in INGREDIENTS]
        need(len(poses) == 5 and exact_list([p["food_handle"] for p in poses], expected),
             "Expected one measured raised-right-hand chop pose for every food")
        heights, errors_here = [], []
        for pose in poses:
            errors_here.extend(measured_hand_errors(pose))
            hands = pose["actual_hand_world"]
            height = number(hands[1][1]) - number(hands[0][1])
            need(height > .08 and close(height, pose["actual_right_above_left_m"])
                 and pose["hands_visually_separated"] is True
                 and number(pose["right_hand_additional_lift_m"]) >= .08,
                 "Measured right chopping hand is not at least 8 cm above the left hand")
            grip = distance(pose["knife_world"], hands[1])
            need(grip < .025 and close(grip, pose["knife_grip_to_right_hand_m"]),
                 "Native knife is not at the measured right hand")
            heights.append(height)
        metrics.update(raised_chop_food_count=len(poses), minimum_chop_right_above_left_m=min(heights),
                       maximum_chop_hand_target_error_m=max(errors_here))

    def continuity():
        video = result["video"]
        need(video["continuous"] is True and integer(video["cuts"]) == 0 and close(video["fps"], 10.)
             and close(video["speed_multiplier"], 1.) and integer(video["initial_frames"]) == 1
             and integer(video["final_hold_frames"]) == 30, "Expected continuous 10-fps, 1x recording with 30 hold frames")
        ticks = integer(video["simulation_frames"])
        count = integer(result["frames"])
        need(ticks > 0 and count == ticks+31 == len(frames), "Declared frame count and metadata count disagree")
        need([integer(f["frame_id"]) for f in frames] == list(range(count)), "Frame IDs are missing, reordered or duplicated")
        normal, hold = frames[:ticks+1], frames[ticks+1:]
        need([integer(f["tick"]) for f in normal] == list(range(ticks+1))
             and all(f["final_hold"] is False for f in normal)
             and all(f["final_hold"] is True and f["tick"] == ticks for f in hold),
             "Simulation ticks or final-hold flags are discontinuous")
        times = [number(f["native_time_seconds"]) for f in frames]
        increments = [b-a for a, b in zip(times[:ticks+1], times[1:ticks+1])]
        need(all(.05 <= value <= .15 for value in increments)
             and all(close(t, times[ticks]) for t in times[ticks+1:])
             and close(times[0], 0.) and close(times[-1], result["world_time_seconds"])
             and close(times[-1]-times[0], ticks/10.), "Native metadata clock and 10-Hz frame span disagree")
        need(all(set(f["cameras"]) == {"bird", "human", "robot"}
                 and f["model_input"] is False and f["contains_demo_overlay"] is True for f in frames),
             "Every recorded reference frame must declare all three views and viewer-only overlays")
        metrics.update(metadata_frames=count, simulation_frames=ticks, final_hold_frames=len(hold),
                       native_seconds=times[-1]-times[0], minimum_frame_native_dt=min(increments),
                       maximum_frame_native_dt=max(increments), encoded_video_frames="NOT_DECODED")

    def owned_cleanup():
        need(cleanup["owned_environment_closed"] is True and integer(cleanup["physical_gpu"]) == 0
             and integer(cleanup["signals_to_other_processes"]) == 0
             and integer(cleanup["pid"]) == integer(freeze["pid"]), "Owned native cleanup receipt is missing or inconsistent")

    for name, function in (
            ("scripted_reference_zero_model_scope", scope), ("same_native_object_bindings", native_ids),
            ("exact_five_foods_washed_chopped_added", prepared), ("same_id_native_food_to_pot_membership", membership),
            ("current_native_eight_dining_supports", terminal_state), ("same_cooked_pot_carried_by_robot", pot_delivery),
            ("empty_hands_closed_containers_no_pending_jobs", free_hands_and_closed_containers),
            ("ten_initial_native_food_clearances", initial_clearance), ("qualified_25_second_cooking_events", cooking_timer),
            ("native_stir_boundaries_and_measured_samples", stir_samples), ("five_raised_right_hand_chop_poses", chopping),
            ("continuous_10fps_metadata_and_declared_frame_count", continuity), ("owned_native_cleanup", owned_cleanup)):
        check(name, function)
    report.update(status="PASS" if all(checks.values()) else "FAIL", check_count=len(checks))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Completed v5 native reference output directory")
    args = parser.parse_args()
    destination = Path(args.out) / "independent_v5_json_audit.json"
    if destination.exists():
        raise FileExistsError("Preserve the existing v5 receipt; do not overwrite it")
    report = audit(args.out)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
