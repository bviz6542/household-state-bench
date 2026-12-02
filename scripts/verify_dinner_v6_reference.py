"""Check v6 scripted-reference JSON; video decoding and visual review are separate.

Saved working samples support sampled motion checks, not a claim that every
native frame, contact force, fluid state or camera view was independently tested.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


FOODS = ("tomato_a", "tomato_b", "potato", "carrot", "onion")
SETTINGS = ("plate_1", "plate_2", "spoon_1", "spoon_2", "napkin_1", "napkin_2", "bread_side")
DINING = SETTINGS + ("meal_pot",)
NATIVE_CLOCK_TOLERANCE_SECONDS = .008
NATIVE_FRAME_DT_BOUNDS_SECONDS = (.09, .11)


def need(value, message):
    if not value:
        raise ValueError(message)


def num(value):
    need(type(value) in (int, float) and math.isfinite(value), "Missing/nonfinite number")
    return float(value)


def close(a, b, tolerance=1e-6):
    return abs(num(a)-num(b)) <= tolerance


def exact(values, expected):
    return isinstance(values, list) and Counter(values) == Counter(expected)


def all_true(mapping, expected):
    return isinstance(mapping, dict) and set(mapping) == set(expected) and all(v is True for v in mapping.values())


def dist(a, b):
    need(isinstance(a, list) and isinstance(b, list) and len(a) == len(b) == 3, "Missing three-vector")
    return math.sqrt(sum((num(x)-num(y))**2 for x, y in zip(a, b)))


def hand_errors(sample):
    hands, targets, errors = (sample[k] for k in ("actual_hand_world", "target_hand_world", "hand_target_distances_m"))
    need(all(isinstance(x, list) and len(x) == 2 for x in (hands, targets, errors)), "Missing two-hand measurements")
    need(all(close(dist(hands[i], targets[i]), errors[i]) and 0 <= num(errors[i]) < .08 for i in (0, 1)),
         "Actual hand-to-target geometry disagrees or exceeds 8 cm")


def audit(directory):
    directory = Path(directory)
    report = dict(status="FAIL", validation_scope="V6_SCRIPTED_REFERENCE_JSON_ONLY", model_requests=None,
                  training_steps=None, checks={}, errors={}, metrics={}, unverified={
                      "encoded_video_decode": "NOT_RUN_SEPARATE_REQUIRED",
                      "every_native_frame_motion": "NOT_AVAILABLE_SPARSE_WORKING_SAMPLES",
                      "camera_readability": "REQUIRES_VISUAL_REVIEW", "contact_and_fluid_physics": "NOT_SIMULATED"})
    report["clock_contract"] = dict(
        native_to_workflow_boundary_tolerance_seconds=NATIVE_CLOCK_TOLERANCE_SECONDS,
        consecutive_native_frame_dt_bounds_seconds=list(NATIVE_FRAME_DT_BOUNDS_SECONDS),
        native_phase_duration_tolerance_seconds=1e-6,
        basis="Native physics uses fixed 0.008 s substeps; logical control ticks are 0.1 s. "
              "Native frame increments can be 0.096/0.104 s. Stored clocks are never rounded or changed.")
    names = ("result.json", "events.json", "terminal_native_evidence.json", "execution_freeze.json",
             "ingredient_membership.json", "stirring_audit.json", "chop_motion_audit.json", "owned_cleanup.json", "frame_metadata.jsonl")
    data = {}
    for name in names:
        try:
            raw = (directory/name).read_text(encoding="utf-8")
            data[name] = [json.loads(x) for x in raw.splitlines()] if name.endswith("jsonl") else json.loads(raw)
        except (OSError, ValueError) as error:
            report["errors"][name] = str(error)
    report["checks"]["required_files_readable"] = len(data) == len(names)
    if len(data) != len(names):
        return report
    result, events, terminal, freeze, members, stirring, chopping, cleanup, frames = (data[n] for n in names)
    workflow, ids = result["workflow"], terminal["native_object_ids"]

    def check(name, operation):
        try:
            operation()
            report["checks"][name] = True
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
            report["checks"][name] = False
            report["errors"][name] = str(error)

    def scope():
        need(result["scenario_id"] == freeze["scenario"] == stirring["scenario_id"] == chopping["scenario_id"] == "dinner_preparation_v6", "Explicit v6 identity required")
        need(result["mode"] == "scripted_kinematic_native_reference_not_VLM_or_RL" and freeze["robot_controller"] == "scripted_reference"
             and freeze["implementation"] == "scripted_kinematic_native_reference" and freeze["setup_only"] is False, "Not a full scripted reference")
        need(all(type(x) is int and x == 0 for x in (freeze["model_requests"], freeze["training_steps"], stirring["model_requests"], chopping["model_requests"])), "Explicit zero model/training counters required")
        need(result["gpu"] == "physical_0" and type(freeze["physical_gpu"]) is int and freeze["physical_gpu"] == 0, "Wrong physical GPU")
        report.update(model_requests=0, training_steps=0, seed=freeze["seed"])

    def foods_and_terminal():
        need(set(ids) == set(FOODS+DINING) and all(type(v) is int and v >= 0 for v in ids.values())
             and len(set(ids.values())) == len(ids), "Exact distinct task native IDs required")
        need(exact(result["ingredient_ids"], FOODS) and set(result["objects"]) == set(ids)
             and all(result["objects"][k]["native_id"] == v for k, v in ids.items()), "Result object identity mismatch")
        for key in ("washed", "chopped", "added", "stirred_after_add"):
            need(exact(workflow[key], FOODS), "Incomplete workflow " + key)
        for kind in ("wash_finished", "chop_finished"):
            need(exact([e["object_id"] for e in events if e["type"] == kind], FOODS), "Expected five " + kind + " events")
        need(exact(terminal["washed_ids"], FOODS) and exact(terminal["added_ids"], FOODS) and set(members) == set(FOODS), "Missing current native food evidence")
        need(all(members[k]["native_id"] == ids[k] and members[k]["pot_native_id"] == ids["meal_pot"] and members[k]["actual_release_at_pot"] is True for k in FOODS), "Same-ID pot membership failed")
        need(result["success"] is True and result["status"] == "complete" and workflow["success"] is True
             and workflow["semantic_complete"] is True and terminal["observed"] is True, "Task not complete")
        need(all_true(terminal["dining_support"], DINING) and all_true(terminal["dining_unheld"], DINING)
             and result["final_native_on_dining_table"] == terminal["dining_support"], "Eight current native dining supports required")

    def add_stir_order():
        starts = [(i, e) for i, e in enumerate(events) if e["type"] == "stir_started"]
        finishes = [(i, e) for i, e in enumerate(events) if e["type"] == "stir_finished"]
        adds = [(i, e) for i, e in enumerate(events) if e["type"] == "transport_finished" and e.get("destination") == "pot"]
        need(exact([e["object_id"] for _, e in starts], FOODS) and exact([e["object_id"] for _, e in finishes], FOODS)
             and exact([e["object_id"] for _, e in adds], FOODS), "Exactly five successful add/stir pairs required")
        need(not any(e["type"] in ("stir_cancelled", "cooking_cancelled") for e in events), "Cancelled stage present")
        for key in FOODS:
            ai, added = next(x for x in adds if x[1]["object_id"] == key)
            si, started = next(x for x in starts if x[1]["object_id"] == key)
            fi, finished = next(x for x in finishes if x[1]["object_id"] == key)
            need(ai < si < fi and added["actor"] == started["actor"] == finished["actor"] == "human" and added["succeeded"] is True, "Add/stir ordering failed: " + key)
            need(started["pot_id"] == finished["pot_id"] == "meal_pot" and close(started["duration_seconds"], 4.) and close(finished["elapsed_seconds"], 4.), "Wrong short-stir identity or duration")
            between = events[si+1:fi]
            need(not any(e["type"] in ("wash_started", "chop_started") or e["type"] in ("transport_requested", "transport_finished") and e.get("actor") == "human" for e in between), "Human transport/work overlaps required stirring")
            reset = [num(e["time_seconds"]) for e in between if e["type"] == "stir_blocked"]
            need(close(num(finished["time_seconds"])-max([num(started["time_seconds"])]+reset), 4.), "Qualified short-stir workflow interval is not four seconds")
        report["metrics"]["completed_add_stir_pairs"] = len(starts)

    def stir_geometry_and_final_cook():
        records = stirring["records"]
        need(records == result["stirring"] and stirring["ladle_native_id"] == result["ladle_native_id"] not in ids.values(), "Stir audit copy/ladle identity mismatch")
        keys = [("per_add", key) for key in FOODS]+[("final_cook", None)]
        need(set((r["stage"], r["object_id"]) for r in records) == set(keys), "Six explicitly labelled native stir groups required")
        final_start = None
        for stage, key in keys:
            group = [r for r in records if (r["stage"], r["object_id"]) == (stage, key)]
            need(len(group) >= 3 and group[0]["boundary"] == "started" and group[-1]["boundary"] == "finished"
                 and all(r["boundary"] == "working" for r in group[1:-1]), "Missing native stir boundary/working sample")
            times = [num(r["native_time_seconds"]) for r in group]
            duration = 4. if stage == "per_add" else 25.
            need(close(times[-1]-times[0], duration) and all(0 < b-a <= 2.1+1e-6 for a, b in zip(times, times[1:])), "Native stirring interval or sample spacing failed")
            for i, record in enumerate(group):
                sample = record["audit"]
                need(sample["ladle_native_id"] == result["ladle_native_id"] and sample["human_uid"] == 1
                     and sample["native_clock_matches_sample"] is True and close(sample["native_time_seconds"], times[i]), "Native stir identity/clock mismatch")
                hand_errors(sample)
                if i == 0:
                    need(close(sample["motion_sample_dt_seconds"], 0.) and sample["stir_motion_valid"] is False, "Uncredited zero-dt starting snap required")
                    continue
                need(all(sample[k] is True for k in ("ladle_grasped", "bowl_inside_pot", "human_at_stove", "stir_motion_valid"))
                     and 0 <= num(sample["right_hand_grip_distance_m"]) < .025
                     and num(sample["right_hand_delta_m"]) > 1e-5 and 0 < num(sample["motion_sample_dt_seconds"]) <= .5, "Actual ladle grasp/inside/hand movement evidence failed")
            if stage == "final_cook":
                final_start = times[0]
        cooking = [e for e in events if e["type"] == "cooking_started"]
        ready = [e for e in events if e["type"] == "meal_ready"]
        need(len(cooking) == len(ready) == 1 and close(cooking[0]["duration_seconds"], 25.)
             and close(workflow["cook_elapsed_seconds"], 25.) and close(freeze["timings"]["cook"], 25.), "Separate final 25-second cook required")
        last_stir = max(num(e["time_seconds"]) for e in events if e["type"] == "stir_finished")
        need(num(cooking[0]["time_seconds"]) >= last_stir and final_start >= last_stir, "Final cook overlaps a per-add stir")
        blocked = [num(e["time_seconds"]) for e in events if e["type"] == "cooking_blocked"]
        need(close(num(ready[0]["time_seconds"])-max([num(cooking[0]["time_seconds"])]+blocked), 25.), "Final cook qualified interval failed")
        native_ready = next(r["native_time_seconds"] for r in records if r["stage"] == "final_cook" and r["boundary"] == "finished")
        need(close(native_ready, ready[0]["time_seconds"], NATIVE_CLOCK_TOLERANCE_SECONDS+1e-9), "Native final cook/readiness clocks disagree beyond one 8 ms physics substep")
        report["metrics"]["native_to_workflow_ready_clock_difference_seconds"] = abs(num(native_ready)-num(ready[0]["time_seconds"]))
        report["metrics"].update(native_stir_groups=6, per_add_seconds=4., final_cook_seconds=25., sparse_native_records=len(records))

    def knife_geometry():
        # This is a strict v6 evidence schema; absence is a failure, not a v5 fallback.
        records = chopping["records"]
        need(exact([r["object_id"] for r in records if r["boundary"] == "finished"], FOODS), "Five actual finished knife audits required")
        for key in FOODS:
            group = [r for r in records if r["object_id"] == key]
            need(group[0]["boundary"] == "started" and group[-1]["boundary"] == "finished", "Missing chopping boundaries")
            for record in group:
                sample = record["audit"]
                need(record["native_object_id"] == ids[key] and record["food_released"] is True
                     and record["food_supported"] is True, "Food must be released and natively supported on the board")
                need(sample["human_ee_index"] == 1 and sample["knife_grasped"] is True
                     and sample["grasped_native_id"] == sample["knife_native_id"] == chopping["knife_native_id"], "Actual right EE1 knife ownership required")
                hand_errors(sample)
                # The physical handle target is the palm offset, not the wrist EE.
                grip = dist(sample["knife_grip_world"], sample["right_hand_grip_world"])
                need(grip < .025 and close(grip, sample["knife_grip_error_m"]), "Canonical knife handle is not at the measured palm grip")
                if record["boundary"] != "started":
                    need(sample["chop_motion_valid"] is True, "Native chopping motion was not valid")
        need(chopping["knife_native_id"] not in ids.values() and chopping["knife_native_id"] != result["ladle_native_id"], "Tool aliases a task object/ladle")

    def human_contributions_and_pot():
        def native_transport(actor, key, source, destination):
            for start_index, request in enumerate(events):
                if request["type"] != "transport_requested" or (request.get("actor"), request.get("object_id"), request.get("source"), request.get("destination")) != (actor, key, source, destination):
                    continue
                finish = next((i for i in range(start_index+1, len(events)) if events[i]["type"] == "transport_finished" and events[i].get("transport_id") == request["transport_id"] and events[i].get("succeeded") is True), None)
                if finish is None:
                    continue
                uid = 1 if actor == "human" else 0
                native = [e for e in events[start_index+1:finish] if e["type"] in ("native_grasp", "native_release") and e.get("actor_uid") == uid and e.get("native_id") == ids[key]]
                if len(native) == 2 and native[0]["type"] == "native_grasp" and native[1]["type"] == "native_release" and native[1]["destination"] == destination:
                    return True
            return False
        need(any(native_transport("human", key, "fridge", "input_counter") for key in FOODS), "No actual human fridge-to-input supply")
        need(any(native_transport("human", key, "storage", "dining_table") for key in SETTINGS), "No actual human setting transport")
        need(native_transport("robot", "meal_pot", "pot", "dining_table") and terminal["same_pot_id_verified"] is True
             and terminal["pot_carried_by_robot"] is True and result["same_cooking_and_serving_pot_native_id"] == ids["meal_pot"], "Same cooked pot was not delivered by Spot")
        need(len(result["cooking_stove_checks"]) == 2 and all(e["on_stove"] is True and e["native_id"] == ids["meal_pot"] for e in result["cooking_stove_checks"]), "Same pot must stay on stove during cooking")

    def cleanup_and_frames():
        need(all_true(terminal["hands_free"], ("human", "robot")) and all_true(terminal["containers_closed"], ("fridge", "storage"))
             and terminal["native_jobs_empty"] is True and terminal["container_claims_empty"] is True
             and workflow["chopping_tool_held"] is False and workflow["stirring_object"] is None, "Hands/tool/containers/jobs not settled")
        need(cleanup["owned_environment_closed"] is True and cleanup["physical_gpu"] == 0 and cleanup["signals_to_other_processes"] == 0 and cleanup["pid"] == freeze["pid"], "Owned native cleanup mismatch")
        video, n = result["video"], result["video"]["simulation_frames"]
        need(type(n) is int and n > 0 and video["continuous"] is True and video["cuts"] == 0 and close(video["fps"], 10.)
             and close(video["speed_multiplier"], 1.) and video["initial_frames"] == 1 and video["final_hold_frames"] == 30, "Wrong continuous 10-fps recording contract")
        need(len(frames) == result["frames"] == n+31 and [f["frame_id"] for f in frames] == list(range(len(frames)))
             and [f["tick"] for f in frames[:n+1]] == list(range(n+1)), "Missing, duplicate or reordered metadata frames")
        need(all(f["final_hold"] is False for f in frames[:n+1]) and all(f["final_hold"] is True and f["tick"] == n for f in frames[n+1:])
             and all(set(f["cameras"]) == {"bird", "human", "robot"} and f["model_input"] is False for f in frames), "View/hold metadata mismatch")
        times = [num(f["native_time_seconds"]) for f in frames]
        increments = [b-a for a, b in zip(times[:n], times[1:n+1])]
        need(close(times[0], 0.) and close(times[-1], result["world_time_seconds"])
             and close(times[n], n/10., NATIVE_CLOCK_TOLERANCE_SECONDS+1e-9)
             and all(NATIVE_FRAME_DT_BOUNDS_SECONDS[0] <= dt <= NATIVE_FRAME_DT_BOUNDS_SECONDS[1] for dt in increments)
             and all(close(t, times[n]) for t in times[n+1:]), "Native recording clock is discontinuous")
        report["metrics"].update(metadata_frames=len(frames), native_seconds=times[n], encoded_frames="NOT_DECODED")
        report["metrics"].update(minimum_native_frame_dt=min(increments), maximum_native_frame_dt=max(increments),
                                 native_to_nominal_final_tick_difference_seconds=abs(times[n]-n/10.))

    for name, operation in (("scripted_zero_model_scope", scope), ("five_foods_and_eight_native_supports", foods_and_terminal),
                            ("five_add_then_stir_sequences", add_stir_order), ("native_stir_samples_and_separate_cook", stir_geometry_and_final_cook),
                            ("actual_right_knife_grasp_and_board_food", knife_geometry), ("human_supply_setting_and_spot_pot", human_contributions_and_pot),
                            ("owned_cleanup_and_full_frame_metadata", cleanup_and_frames)):
        check(name, operation)
    report.update(status="PASS" if all(report["checks"].values()) else "FAIL", check_count=len(report["checks"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--receipt-name", default="independent_v6_json_audit.json",
                        help="New JSON receipt basename; an existing receipt is never overwritten")
    args = parser.parse_args()
    if (not args.receipt_name.endswith(".json") or Path(args.receipt_name).name != args.receipt_name
            or any(c in args.receipt_name for c in ("/", "\\", ":"))):
        parser.error("--receipt-name must be a JSON filename without directories")
    directory = Path(args.out)
    destination = directory/args.receipt_name
    if destination.exists():
        raise FileExistsError("Preserve the existing v6 audit; do not overwrite it")
    try:
        report = audit(directory)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
        report = dict(status="FAIL", validation_scope="V6_SCRIPTED_REFERENCE_JSON_ONLY", error=repr(error))
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
