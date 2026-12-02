"""Check saved v7 native/reference JSON, not video pixels or learned performance."""
import argparse
import json
from pathlib import Path
import runpy


# Reuse only pure stdlib scalar/geometry helpers, never the v6 audit or main.
_shared = runpy.run_path(str(Path(__file__).with_name("verify_dinner_v6_reference.py")))
num, close, exact, all_true, dist, hand_errors = (_shared[k] for k in
    ("num", "close", "exact", "all_true", "dist", "hand_errors"))
FOODS, SETTINGS = _shared["FOODS"], _shared["SETTINGS"]
DINING = SETTINGS + ("meal_pot",)
TOOLS = ("kitchen_knife", "cutting_board")
CLOCK_TOLERANCE = .008
MISSION = "Prepare dinner for two with the person and tidy the work area. Place the meal and tableware on the dining table."


def need(value, message):
    if not value:
        raise ValueError(message)


def validate_chop_boundaries(rows, events, required_seconds):
    """Exclude only one exact zero-dt repeat of the initial native observation."""
    need(len(rows) >= 3 and rows[0]["boundary"] == "started" and rows[-1]["boundary"] == "finished"
         and all(r["boundary"] == "working" for r in rows[1:-1]), "One chop start/finish and later working samples required")
    start, finish = rows[0], rows[-1]
    food, identity, initial = start["object_id"], start["native_object_id"], start["audit"]
    need(num(initial["motion_sample_dt_seconds"]) == num(initial["right_hand_delta_m"]) == num(initial["motion_phase"]) == 0.
         and initial["chop_motion_valid"] is False, "Chop start must be uncredited zero-dt observation")
    duplicates, valid_working, previous = 0, 0, num(start["native_time_seconds"])
    for row in rows:
        sample = row["audit"]; timestamp = num(row["native_time_seconds"])
        need(row["object_id"] == food and row["native_object_id"] == identity
             and close(sample["native_time_seconds"], timestamp) and sample["native_clock_matches_sample"] is True, "Chop identity/fresh native clock mismatch")
        if row is start:
            continue
        duplicate = (row["boundary"] == "working" and timestamp == start["native_time_seconds"] and sample == initial)
        if duplicate:
            duplicates += 1
            need(duplicates <= 1 and valid_working == 0, "Only one exact initial chop observation may be repeated")
            continue
        need(timestamp > previous and sample["chop_motion_valid"] is True and 0 < num(sample["motion_sample_dt_seconds"]) <= .5
             and num(sample["right_hand_delta_m"]) > 1e-5, "Later working/finished chop requires positive actual native motion")
        previous = timestamp
        valid_working += row["boundary"] == "working"
    need(valid_working >= 1 and close(num(finish["native_time_seconds"])-num(start["native_time_seconds"]), required_seconds), "Actual chop duration or positive working sample missing")
    began, ended = ([e for e in events if e["type"] == kind and e.get("object_id") == food] for kind in ("chop_started", "chop_finished"))
    need(len(began) == len(ended) == 1 and close(began[0]["duration_seconds"], required_seconds), "Unique matching workflow chop boundaries required")
    first, last = num(began[0]["time_seconds"]), num(ended[0]["time_seconds"])
    resets = [num(e["time_seconds"]) for e in events if e["type"] == "work_blocked" and e.get("kind") == "chop" and e.get("object_id") == food]
    need(all(first <= t <= last for t in resets), "Chop work reset lies outside its stage")
    qualified_start = max([first]+resets)
    need(close(last-qualified_start, required_seconds), "Zero-dt observation cannot count toward qualified workflow chopping")
    need(close(start["native_time_seconds"], qualified_start, CLOCK_TOLERANCE+1e-9)
         and close(finish["native_time_seconds"], last, CLOCK_TOLERANCE+1e-9), "Native/workflow chop boundary exceeds 8 ms quantization")
    return dict(excluded_initial_duplicates=duplicates, positive_working_samples=valid_working,
                native_duration_seconds=num(finish["native_time_seconds"])-num(start["native_time_seconds"]), qualified_workflow_seconds=last-qualified_start)


def audit(directory):
    directory = Path(directory)
    report = dict(status="FAIL", validation_scope="V7_SCRIPTED_REFERENCE_JSON_ONLY", checks={}, errors={}, metrics={},
        model_requests=None, training_steps=None, clock_contract=dict(native_workflow_boundary_tolerance_seconds=.008,
        consecutive_native_dt_seconds=[.09, .11], native_phase_duration_tolerance_seconds=1e-6,
        basis="Native 8 ms physics substeps yield 0.096/0.104 s frames for nominal 0.1 s control; no stored clocks are rounded."),
        unverified=dict(video_decode="SEPARATE_REQUIRED", raw_image_readability="OPERATOR_REVIEW_REQUIRED",
            per_frame_hand_motion="NOT_CLAIMED_SPARSE_AUDITS", pixel_text_OCR="NOT_RUN_METADATA_WHITELIST_ONLY",
            contact_forces_and_fluid_physics="NOT_VALIDATED", learned_locomotion="NOT_A_LEARNED_POLICY"))
    names = ("result.json", "events.json", "terminal_native_evidence.json", "execution_freeze.json",
        "ingredient_membership.json", "stirring_audit.json", "chop_motion_audit.json", "owned_cleanup.json",
        "frame_metadata.jsonl", "serving_handoff_audit.json", "locomotion_audit.json")
    data = {}
    for name in names:
        try:
            text = (directory/name).read_text(encoding="utf-8")
            data[name] = [json.loads(line) for line in text.splitlines()] if name.endswith("jsonl") else json.loads(text)
        except (OSError, ValueError) as error:
            report["errors"][name] = str(error)
    report["checks"]["required_files_readable"] = len(data) == len(names)
    if len(data) != len(names):
        return report
    result, events, terminal, freeze, members, stir, chop, cleanup, frames, handoff, locomotion = (data[k] for k in names)
    workflow, ids, tool_ids = result["workflow"], terminal["native_object_ids"], terminal["cleanup_native_object_ids"]

    def check(name, operation):
        try:
            operation(); report["checks"][name] = True
        except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
            report["checks"][name] = False; report["errors"][name] = str(error)

    def actual_transport(actor, key, source, destination):
        for start, request in enumerate(events):
            if request["type"] != "transport_requested" or (request.get("actor"), request.get("object_id"), request.get("source"), request.get("destination")) != (actor, key, source, destination):
                continue
            end = next((i for i in range(start+1, len(events)) if events[i]["type"] == "transport_finished"
                        and events[i].get("transport_id") == request["transport_id"] and events[i].get("succeeded") is True), None)
            if end is None:
                continue
            uid, native_id = (1 if actor == "human" else 0), dict(ids, **tool_ids)[key]
            native = [(i, events[i]) for i in range(start+1, end) if events[i]["type"] in ("native_grasp", "native_release")
                      and events[i].get("actor_uid") == uid and events[i].get("native_id") == native_id]
            if len(native) == 2 and native[0][1]["type"] == "native_grasp" and native[1][1]["type"] == "native_release" and native[1][1]["destination"] == destination:
                return dict(request_index=start, finish_index=end, release=native[1][1], finish=events[end])
        return None

    def scope_and_goals():
        need(result["scenario_id"] == freeze["scenario"] == stir["scenario_id"] == chop["scenario_id"] == "dinner_preparation_v7", "Explicit v7 identity required")
        need(result["mode"] == "scripted_kinematic_native_reference_not_VLM_or_RL" and freeze["robot_controller"] == "scripted_reference"
             and freeze["implementation"] == "scripted_kinematic_native_reference" and freeze["setup_only"] is False, "Not a full scripted reference")
        need(all(type(v) is int and v == 0 for v in (freeze["model_requests"], freeze["training_steps"], stir["model_requests"], chop["model_requests"])), "Explicit zero model/training counters required")
        need(result["gpu"] == "physical_0" and freeze["physical_gpu"] == 0, "Wrong physical GPU")
        need(set(ids) == set(FOODS+DINING) and set(tool_ids) == set(TOOLS) and len(set(list(ids.values())+list(tool_ids.values()))) == 15, "Separate 13 goal/two cleanup native IDs required")
        need(set(result["objects"]) == set(FOODS+DINING+TOOLS) and all(result["objects"][k]["native_id"] == v for k, v in dict(ids, **tool_ids).items()), "Actual object bindings disagree")
        for name in ("washed", "chopped", "added", "stirred_after_add"):
            need(exact(workflow[name], FOODS), "Incomplete workflow " + name)
        need(exact(result["ingredient_ids"], FOODS) and exact(terminal["washed_ids"], FOODS) and exact(terminal["added_ids"], FOODS), "Five current native foods required")
        need(set(members) == set(FOODS) and all(members[k]["native_id"] == ids[k] and members[k]["pot_native_id"] == ids["meal_pot"] and members[k]["actual_release_at_pot"] is True for k in FOODS), "Same-ID native pot membership failed")
        for kind in ("wash_finished", "chop_finished"):
            need(exact([e["object_id"] for e in events if e["type"] == kind], FOODS), "Expected five " + kind)
        need(result["status"] == "complete" and result["success"] is True and workflow["success"] is True and terminal["observed"] is True, "Task incomplete")
        need(all_true(terminal["dining_support"], DINING) and all_true(terminal["dining_unheld"], DINING)
             and result["final_native_on_dining_table"] == terminal["dining_support"], "Eight current dining supports required")
        report.update(model_requests=0, training_steps=0, seed=freeze["seed"])

    def add_stir_sequence():
        starts = [(i, e) for i, e in enumerate(events) if e["type"] == "stir_started"]
        finishes = [(i, e) for i, e in enumerate(events) if e["type"] == "stir_finished"]
        adds = [(i, e) for i, e in enumerate(events) if e["type"] == "transport_finished" and e.get("destination") == "pot"]
        need(all(exact([e["object_id"] for _, e in rows], FOODS) for rows in (starts, finishes, adds)), "Exactly five add/stir sequences required")
        for key in FOODS:
            ai, added = next(x for x in adds if x[1]["object_id"] == key)
            si, start = next(x for x in starts if x[1]["object_id"] == key)
            fi, finish = next(x for x in finishes if x[1]["object_id"] == key)
            need(ai < si < fi and added["actor"] == "human" and added["succeeded"] is True
                 and close(start["duration_seconds"], 4.) and close(finish["elapsed_seconds"], 4.), "Add/short stir ordering failed")
            between = events[si+1:fi]
            need(not any(e["type"] in ("wash_started", "chop_started") or e["type"] in ("transport_requested", "transport_finished") and e.get("actor") == "human" for e in between), "Human work overlaps stirring")
            resets = [num(e["time_seconds"]) for e in between if e["type"] == "stir_blocked"]
            need(close(num(finish["time_seconds"])-max([num(start["time_seconds"])]+resets), 4.), "Short stir qualified time is not four seconds")

    def stirring_in_rendered_liquid():
        records = stir["records"]
        need(records == result["stirring"] and stir["ladle_native_id"] == result["ladle_native_id"], "Stir audit/ladle mismatch")
        groups = [("per_add", k) for k in FOODS]+[("final_cook", None)]
        need(set((r["stage"], r["object_id"]) for r in records) == set(groups), "Six native stir phases required")
        qualified = []
        for stage, key in groups:
            rows = [r for r in records if (r["stage"], r["object_id"]) == (stage, key)]
            need(len(rows) >= 3 and rows[0]["boundary"] == "started" and rows[-1]["boundary"] == "finished" and all(r["boundary"] == "working" for r in rows[1:-1]), "Missing stir boundaries/working samples")
            times = [num(r["native_time_seconds"]) for r in rows]
            need(close(times[-1]-times[0], 4. if stage == "per_add" else 25.) and all(0 < b-a <= 2.1+1e-6 for a, b in zip(times, times[1:])), "Native phase duration/sample spacing failed")
            for i, row in enumerate(rows):
                sample = row["audit"]; hand_errors(sample)
                need(close(sample["native_time_seconds"], times[i]) and sample["native_clock_matches_sample"] is True and sample["ladle_native_id"] == result["ladle_native_id"], "Stir native clock/identity mismatch")
                if i == 0:
                    need(close(sample["motion_sample_dt_seconds"], 0.) and sample["stir_motion_valid"] is False, "Initial zero-dt sample cannot be work")
                    continue
                need(all(sample[k] is True for k in ("ladle_grasped", "bowl_inside_pot", "human_at_stove", "stir_motion_valid", "liquid_contact_valid", "actual_drawable_frames_match_binding", "actual_keep_transform_matches")), "Native grasp/motion/rendered-liquid proof failed")
                need(sample["human_ee_index"] == 1 and sample["grasped_native_id"] == result["ladle_native_id"]
                     and 0 <= num(sample["right_hand_grip_distance_m"]) < .025 and num(sample["right_hand_delta_m"]) > 1e-5
                     and 0 < num(sample["motion_sample_dt_seconds"]) <= .5, "Actual ladle/palm/hand movement failed")
                need(.98 <= num(sample["bowl_submerged_fraction"]) <= 1. and .03 <= num(sample["center_depth_below_surface_m"]) <= .075
                     and sample["soup_surface_source"] == "actual_drawable_archived_12x20_upper_triangles"
                     and num(sample["bowl_mesh_sample_count"]) > 0, "Insufficient immersion against actual rendered soup geometry")
                qualified.append(sample)
        cooking, ready = ([e for e in events if e["type"] == kind] for kind in ("cooking_started", "meal_ready"))
        need(len(cooking) == len(ready) == 1 and close(cooking[0]["duration_seconds"], 25.) and close(workflow["cook_elapsed_seconds"], 25.), "Separate final 25-second cook required")
        last_stir = max(num(e["time_seconds"]) for e in events if e["type"] == "stir_finished")
        need(num(cooking[0]["time_seconds"]) >= last_stir, "Final cook overlaps per-add stir")
        resets = [num(e["time_seconds"]) for e in events if e["type"] == "cooking_blocked"]
        need(close(num(ready[0]["time_seconds"])-max([num(cooking[0]["time_seconds"])]+resets), 25.), "Final qualified time failed")
        native_ready = next(r["native_time_seconds"] for r in records if r["stage"] == "final_cook" and r["boundary"] == "finished")
        need(close(native_ready, ready[0]["time_seconds"], CLOCK_TOLERANCE+1e-9), "Native/workflow readiness differs by more than 8 ms")
        report["metrics"].update(liquid_qualified_samples=len(qualified), minimum_submerged_fraction=min(s["bowl_submerged_fraction"] for s in qualified),
            center_depth_range_m=[min(s["center_depth_below_surface_m"] for s in qualified), max(s["center_depth_below_surface_m"] for s in qualified)])

    def knife_grip():
        need(chop["knife_native_id"] == tool_ids["kitchen_knife"], "Cleanup and chopping knife differ")
        need(exact([r["object_id"] for r in chop["records"] if r["boundary"] == "finished"], FOODS), "Five finished knife audits required")
        for row in chop["records"]:
            sample = row["audit"]; hand_errors(sample)
            need(row["native_object_id"] == ids[row["object_id"]] and row["food_released"] is True and row["food_supported"] is True, "Food not released/supported on board")
            grip = dist(sample["knife_grip_world"], sample["right_hand_grip_world"])
            need(sample["human_ee_index"] == 1 and sample["knife_grasped"] is True and sample["grasped_native_id"] == sample["knife_native_id"] == tool_ids["kitchen_knife"]
                 and grip < .025 and close(grip, sample["knife_grip_error_m"]), "Actual right-palm knife grasp failed")
        need(set(r["object_id"] for r in chop["records"]) == set(FOODS), "Unexpected or missing chop food")
        boundaries = {food: validate_chop_boundaries([r for r in chop["records"] if r["object_id"] == food],
                      events, freeze["timings"]["chop"]) for food in FOODS}
        report["metrics"].update(chop_boundaries=boundaries,
            excluded_initial_chop_duplicate_observations=sum(v["excluded_initial_duplicates"] for v in boundaries.values()),
            zero_dt_chop_samples_credited_as_work=0)

    def handoff_cleanup_activity():
        human = actual_transport("human", "meal_pot", "pot", "serving_counter")
        robot = actual_transport("robot", "meal_pot", "serving_counter", "dining_table")
        need(human is not None and robot is not None and human["finish_index"] < robot["request_index"], "Human same-pot handoff must precede robot dining delivery")
        need(len(handoff["records"]) == 1 and handoff["model_input"] is False and handoff["no_completion_text_sent"] is True, "One private native handoff record required")
        row = handoff["records"][0]; proof = row["proof"]
        need(row["actor_uid"] == 1 and proof["actor"] == "human" and proof["object_id"] == "meal_pot" and proof["native_object_id"] == ids["meal_pot"]
             and proof["destination"] == "serving_counter" and all(proof[k] is True for k in ("arrived", "released", "supported", "same_id_verified"))
             and row["tick"] == human["release"]["tick"], "Actual released/supported handoff proof mismatch")
        need(workflow["handoff_complete"] is True and exact(workflow["cleanup_done"], TOOLS)
             and terminal["serving_handoff_verified"] is True and terminal["serving_handoff_pot_native_id"] == ids["meal_pot"], "Missing handoff/cleanup semantic evidence")
        need(terminal["cleanup_native_object_ids"] == workflow["cleanup_native_object_ids"] and all_true(terminal["cleanup_support"], TOOLS)
             and all_true(terminal["cleanup_unheld"], TOOLS), "Current cleanup support/unheld/IDs failed")
        ready = next(i for i, e in enumerate(events) if e["type"] == "meal_ready")
        for key in TOOLS:
            move = actual_transport("human", key, "chopping_board", workflow["cleanup_destination"])
            need(move is not None and move["request_index"] > ready and move["request_index"] > human["finish_index"], "Missing useful actual postcook human cleanup: "+key)
        need(any(actual_transport("human", k, "fridge", "input_counter") is not None for k in FOODS)
             and any(actual_transport("human", k, "storage", "dining_table") is not None for k in SETTINGS), "Actual human ingredient/setting contribution absent")
        need(terminal["same_pot_id_verified"] is True and terminal["pot_carried_by_robot"] is True
             and result["same_cooking_and_serving_pot_native_id"] == ids["meal_pot"], "Same final pot identity failed")

    def locomotion_measurements():
        need(locomotion["authored_gait_not_physical_contact_validation"] is True, "Authored/non-contact scope must be explicit")
        finals = {a["actor_uid"]: a for a in locomotion["final"]}
        need(set(finals) == {0, 1}, "Both final actor locomotion audits required")
        for uid in (0, 1):
            rows = [r for r in locomotion["records"] if r["actor_uid"] == uid]
            need(len(rows) >= 2 and num(finals[uid]["actual_path_distance_m"]) > 0, "Actual sampled locomotion missing")
            samples = [r["audit"] for r in rows]+[finals[uid]]
            need(all(a["actor_uid"] == uid and a["distance_driven"] is True and a["physical_contact_validated"] is False for a in samples), "Actor/path/contact scope mismatch")
            need(any(dist(a["base_position"], b["base_position"]) > .001 for a, b in zip(samples, samples[1:])), "No measured root displacement")
            distances = [num(a["actual_path_distance_m"]) for a in samples]
            need(all(a <= b+1e-6 for a, b in zip(distances, distances[1:])), "Cumulative actual path distance decreases")
            if uid == 1:
                need(len(set(a["native_walk_mocap_frame"] for a in samples)) > 1, "Human native walking mocap frame never changes")
            else:
                joints = [a["leg_joint_positions"] for a in samples]
                need(all(len(v) == 12 for v in joints) and max(max(num(v[i]) for v in joints)-min(num(v[i]) for v in joints) for i in range(12)) > 1e-5, "Spot native leg joints never change")
            report["metrics"]["actor_"+str(uid)+"_actual_path_distance_m"] = finals[uid]["actual_path_distance_m"]
        fit = locomotion["spot_setup_fit"]
        need(0 <= num(fit["maximum_foot_target_error_m"]) <= .025 and fit["physical_contact_validated"] is False, "Spot authored FK foot fit exceeds 25 mm")
        measured = [num(row["error_m"]) for row in fit["sampled_errors"]]
        need(measured and all(0 <= error <= .025 for error in measured) and close(max(measured), fit["maximum_foot_target_error_m"]), "Stored actual foot-fit samples disagree")
        report["metrics"]["spot_setup_maximum_foot_target_error_m"] = fit["maximum_foot_target_error_m"]

    def cleanup_and_continuity():
        need(all_true(terminal["hands_free"], ("human", "robot")) and all_true(terminal["containers_closed"], ("fridge", "storage"))
             and terminal["native_jobs_empty"] is True and terminal["container_claims_empty"] is True
             and workflow["chopping_tool_held"] is False and workflow["stirring_object"] is None, "Hands/tools/containers/jobs not settled")
        need(cleanup["owned_environment_closed"] is True and cleanup["physical_gpu"] == 0 and cleanup["pid"] == freeze["pid"] and cleanup["signals_to_other_processes"] == 0, "Owned environment cleanup failed")
        video, n = result["video"], result["video"]["simulation_frames"]
        need(type(n) is int and n > 0 and video["continuous"] is True and video["cuts"] == 0 and close(video["fps"], 10.) and close(video["speed_multiplier"], 1.)
             and video["initial_frames"] == 1 and video["final_hold_frames"] == 30 and len(frames) == result["frames"] == n+31, "Recording contract/count mismatch")
        need([f["frame_id"] for f in frames] == list(range(len(frames))) and [f["tick"] for f in frames[:n+1]] == list(range(n+1))
             and all(f["final_hold"] is False for f in frames[:n+1]) and all(f["final_hold"] is True and f["tick"] == n for f in frames[n+1:]), "Missing/reordered native frames")
        need(all(set(f["cameras"]) == {"bird", "human", "robot"} and f["model_input"] is False for f in frames), "Reference frame/view metadata mismatch")
        times = [num(f["native_time_seconds"]) for f in frames]; increments = [b-a for a, b in zip(times[:n], times[1:n+1])]
        need(close(times[0], 0.) and close(times[-1], result["world_time_seconds"]) and close(times[n], n/10., CLOCK_TOLERANCE+1e-9)
             and all(.09 <= dt <= .11 for dt in increments) and all(close(t, times[n]) for t in times[n+1:]), "Native clock discontinuity exceeds 8 ms quantum")
        report["metrics"].update(metadata_frames=len(frames), native_seconds=times[n], native_frame_dt_range=[min(increments), max(increments)], encoded_frames="NOT_DECODED")

    def public_input_whitelist():
        top = {"schema", "tick", "native_time_seconds", "frame_id", "public_goal", "action_candidates", "selected_image_order",
               "native_policy_source_views", "dynamic_text", "task_status_text_provided", "contains_demo_overlay", "model_queries", "observation"}
        observation_keys = {"status", "sequence", "tick", "native_time_seconds", "source_cameras", "composite",
                            "total_proposed_model_images", "total_policy_source_views", "model_queries", "dynamic_state_text"}
        composite_keys = {"schema", "image_size", "panels", "has_single_world_projection", "source_view_count", "model_image_count",
                          "dynamic_text", "progress_or_readiness_drawn", "originals_overwritten"}
        actions = ["SUPPLY_INGREDIENT "+k for k in FOODS]+["PLACE_SETTING "+k for k in SETTINGS]+["SERVE_POT", "WAIT"]
        samples, kitchen_cameras = [], []
        for name in ("initial", "before_handoff", "after_handoff"):
            folder = directory/"public_input_samples"/name
            try:
                sample = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise ValueError("Missing/invalid public input sample "+name+": "+str(error)) from error
            need(set(sample) == top and sample["schema"] == "dinner_v7_visual_only_input_sample_v1"
                 and sample["public_goal"] == MISSION and sample["action_candidates"] == actions, "Public text contains unwhitelisted fields/content")
            need(sample["selected_image_order"] == ["bird", "human", "robot"] and sample["native_policy_source_views"] == 4
                 and sample["dynamic_text"] == [] and sample["task_status_text_provided"] is False
                 and sample["contains_demo_overlay"] is False and sample["model_queries"] == 0, "Public sample exposes dynamic task text/overlays")
            observation = sample["observation"]; composite = observation["composite"]
            need(set(observation) == observation_keys and observation["status"] == "CAPTURED_NOT_READABILITY_VALIDATED"
                 and observation["dynamic_state_text"] is False and observation["model_queries"] == 0
                 and observation["total_proposed_model_images"] == 3 and observation["total_policy_source_views"] == 4, "Unknown/dynamic observation metadata")
            need(set(composite) == composite_keys and composite["schema"] == "dinner_bird_composite_v7" and composite["image_size"] == [1200, 800]
                 and composite["dynamic_text"] is False and composite["progress_or_readiness_drawn"] is False
                 and composite["originals_overwritten"] is False and composite["has_single_world_projection"] is False, "Composite adds status text or misstates sources")
            need(set(observation["source_cameras"]) == {"global_bird", "kitchen"} and set(composite["panels"]) == {"global_bird", "kitchen"}, "Exactly two bird-composite native sources required")
            for view in ("bird", "human", "robot", "source_global_bird", "source_kitchen"):
                with (folder/(view+".png")).open("rb") as stream:
                    need(stream.read(8) == b"\x89PNG\r\n\x1a\n", "Missing/invalid PNG source header")
            frame = frames[sample["frame_id"]]
            need(frame["tick"] == sample["tick"] == observation["tick"] and close(frame["native_time_seconds"], sample["native_time_seconds"])
                 and close(observation["native_time_seconds"], sample["native_time_seconds"]), "Public sample does not match a recorded native instant")
            samples.append(sample); kitchen_cameras.append(observation["source_cameras"]["kitchen"])
        need(samples[0]["tick"] == 0 and samples[2]["tick"] == samples[1]["tick"]+1
             and handoff["records"][0]["tick"] == samples[1]["tick"], "Public sample boundaries do not bracket actual handoff")
        need(all(all(camera[k] == kitchen_cameras[0][k] for k in ("eye", "target", "view", "projection", "width", "height")) for camera in kitchen_cameras), "Public kitchen camera changes with task state")
        need(all(f["captions"] == [MISSION] and f["robot_action"] == f["human_action"] == ""
                 and f["task_status_text_provided"] is False and f["model_queries"] == 0 for f in frames), "Frame text exceeds static mission whitelist")
        report["metrics"].update(public_samples=3, proposed_image_count=3, native_policy_source_views=4, static_action_count=len(actions))

    for name, operation in (("scripted_scope_five_foods_eight_supports", scope_and_goals), ("five_add_short_stir_sequences", add_stir_sequence),
        ("actual_rendered_liquid_contact_and_final_cook", stirring_in_rendered_liquid), ("native_right_palm_knife_grasp", knife_grip),
        ("actual_handoff_and_postcook_human_cleanup", handoff_cleanup_activity), ("actual_human_spot_locomotion", locomotion_measurements),
        ("owned_cleanup_full_native_frame_metadata", cleanup_and_continuity), ("public_input_declared_text_whitelist", public_input_whitelist)):
        check(name, operation)
    report.update(status="PASS" if all(report["checks"].values()) else "FAIL", check_count=len(report["checks"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--out", required=True)
    parser.add_argument("--receipt-name", default="independent_v7_json_audit.json")
    args = parser.parse_args()
    if not args.receipt_name.endswith(".json") or Path(args.receipt_name).name != args.receipt_name or any(c in args.receipt_name for c in ("/", "\\", ":")):
        parser.error("--receipt-name must be a new JSON basename")
    destination = Path(args.out)/args.receipt_name
    if destination.exists():
        raise FileExistsError("Preserve the existing receipt; choose a new --receipt-name")
    try:
        report = audit(args.out)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
        report = dict(status="FAIL", validation_scope="V7_SCRIPTED_REFERENCE_JSON_ONLY", error=repr(error))
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
