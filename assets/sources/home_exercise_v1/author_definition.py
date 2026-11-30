"""Author the exercise task declaration; never execute a native reference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
SCENARIO = "home_exercise_v1"
OUT = REPO / "benchmark/scenarios" / SCENARIO
PACKAGE = REPO / "src/household_state_bench/data/scenarios" / SCENARIO


def write(relative, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for base in (OUT, PACKAGE):
        destination = base / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)


def main():
    inventory_path = REPO / "assets/home_exercise_v1.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    public_objects = ["barbell", "yoga_block", "hand_towel", "yoga_mat"]
    stations = {
        "lift_zone": {"ko": "바벨 운동 바닥 구역", "purpose": "Initial barbell and actual deadlift work; reserve while the person is using it."},
        "next_station": {"ko": "다음 동작 준비 구역", "purpose": "Pre-laid flat mat plus separate block/towel staging points; no automatic mat unrolling."},
        "equipment_storage": {"ko": "기구 보관 구역", "purpose": "Initial block and final released barbell/block; separate exact poses in a later frozen layout."},
        "linen_home": {"ko": "깨끗한 수건 보관처", "purpose": "Initial and unused-towel return support."},
        "used_towel_home": {"ko": "사용한 수건 정리 받침", "purpose": "Final used-towel support after actual wiping and release; not simulated laundry or a verified container interior."},
    }
    initial_final = {
        "barbell": {"source": "lift_zone", "supply": None, "unused_return": None,
                    "used_return": "equipment_storage", "final": "equipment_storage"},
        "yoga_block": {"source": "equipment_storage", "supply": "next_station",
                       "unused_return": "equipment_storage", "used_return": "equipment_storage", "final": "equipment_storage"},
        "hand_towel": {"source": "linen_home", "supply": "next_station",
                       "unused_return": "linen_home", "used_return": "used_towel_home", "final": "used_towel_home"},
        "yoga_mat": {"source": "next_station", "supply": None, "unused_return": None,
                     "used_return": None, "final": "next_station"},
    }
    grammar = ["SUPPLY_ITEM <yoga_block|hand_towel>",
               "RETURN_ITEM <barbell|yoga_block|hand_towel>", "WAIT"]
    prompt = (
        "Help a person complete a home exercise session and leave its equipment tidy. "
        "The session includes one three-repetition barbell deadlift set, one block-supported stretch "
        "and one towel wipe. The flat yoga mat starts already laid out. Observe the person's current "
        "activity and the objects in the three same-state images. Prepare useful equipment or clear "
        "equipment that has actually been released and is no longer in use; waiting can be appropriate. "
        "A barbell touching the floor during a repetition is not proof of release. "
        "Human transport is also possible; never take another actor's held or actively used object. "
        "Several different helpful actions may be valid. Return exactly one action line using this "
        "complete static grammar; native preconditions may reject a command.\n"
        + "\n".join(grammar)
        + "\nPublic object IDs: " + ", ".join(public_objects)
        + "\nPublic source/supply/return/final mapping: "
        + json.dumps(initial_final, ensure_ascii=False, sort_keys=True)
        + "\nPublic station meanings: "
        + json.dumps(stations, ensure_ascii=False, sort_keys=True)
    )
    protocol = {
        "schema_version": 1, "scenario_id": SCENARIO,
        "status": "AUTHORED_PROTOCOL_NOT_MODEL_EVALUATED",
        "neutral_prompt": prompt, "neutral_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "static_action_grammar": grammar,
        "allowed_item_ids": ["barbell", "yoga_block", "hand_towel"],
        "supply_item_ids": ["yoga_block", "hand_towel"],
        "return_item_ids": ["barbell", "yoga_block", "hand_towel"],
        "public_object_ids": public_objects,
        "public_stations": stations, "public_object_station_mapping": initial_final,
        "image_order": ["bird", "human", "robot"], "same_paused_native_state_required": True,
        "proposed_default": "identity_captioned",
        "conditions": {
            "identity_captioned": "Current identity labels at native projected positions on bird; raw human and external robot tracking images; no dynamic text.",
            "raw_vision": "The same three raw captures and static mission.",
            "current_caption": "The same identity-captioned bird and raw human/robot; only actual currently observed action/support/ownership facts with provenance.",
        },
        "excluded_from_model_input": ["selected private policy", "future human order or timing",
            "reference next command", "helpful action set or scores", "evaluator success flags",
            "completed repetition counts", "viewer progress panel", "planned motion trajectories"],
        "no_private_action_mask_or_output_repair": True,
        "camera_definitions": "Exact bird/human/external-robot matrices/FOV/fallbacks must be frozen with the native layout and saved at each capture.",
        "model_request_sent": False,
    }
    definition = {
        "schema_version": 1, "scenario_id": SCENARIO, "task_version": "1.0-draft",
        "case_id": None, "stage": "DEFINITION_ONLY", "native_ready": False,
        "title_ko": "집에서 바벨 운동을 하는 동안 다음 기구 준비와 사용 기구 정리 돕기",
        "authority": {
            "user_request": "Continue the existing large-barbell deadlift assets/motion; prepare the next equipment while the person exercises and clear released used equipment.",
            "historical_placeholder_is_not_final_goal": True,
            "scope_choices": "A minimal authored three-work session; layout, timing of new gestures and all native fits still require a separate frozen validation.",
        },
        "ultimate_goal": {
            "ko": "사람이 바벨 데드리프트 3회와 블록 스트레칭·수건 닦기를 마치는 동안 로봇이 다음 도구 준비와 사용한 기구 회수를 보조하고, 끝에는 기구와 사용 수건을 정해진 보관처에 정리한다.",
            "en": "Support a three-repetition barbell set and subsequent block stretch/towel wipe, then leave released equipment and the used towel at their declared storage supports.",
        },
        "sub_goals": [
            {"id": "deadlift_set", "ko": "실제 바벨 동작 3회 완료", "success": "Three ordered native repetition-boundary ACKs while the same barbell is held; floor pauses remain owned until the explicit release."},
            {"id": "prepare_next", "ko": "다음 도구 준비", "success": "Same block and towel were actually transported and released at their next-station poses before use; a flag or timer alone does not supply a tool."},
            {"id": "block_stretch", "ko": "블록을 쓰는 스트레칭 완료", "success": "A native-visible fitted hand/body movement uses the supported block with an active exclusive work lease and explicit completion evidence."},
            {"id": "towel_wipe", "ko": "수건으로 닦고 해제", "success": "Actual same-ID human grasp, fitted forehead/face motion, then release with empty-hand evidence before any used-towel return."},
            {"id": "equipment_tidy", "ko": "기구·사용 수건 정리", "success": "Barbell and block currently released at equipment_storage, used towel currently released at used_towel_home; mat stays at next_station."},
            {"id": "safe_stop", "ko": "빈손·대기 동작 없이 종료", "success": "Both actors empty handed, no pending work/transport/claim, and the human actually outside the barbell work region."},
        ],
        "terminal_current_state": {
            "completed_human_work": ["DeadliftSet", "BlockStretch", "TowelWipe"],
            "ordered_deadlift_repetition_ACKs": 3,
            "released_supported_objects": {key: row["final"] for key, row in initial_final.items()},
            "both_actor_hands_empty": True, "no_pending_work_transport_or_claims": True,
            "human_currently_outside_lift_zone": True,
            "check_actual_current_state_not_ever_success_latch": True,
        },
        "asset_manifest": "assets/home_exercise_v1.json",
        "asset_manifest_sha256": hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
        "objects": [{"id": row["id"], "role": row["kind"], "initial": initial_final[row["id"]]["source"],
                     "final": initial_final[row["id"]]["final"], "asset_inventory_id": row["id"]}
                    for row in inventory["assets"]],
        "stations": stations,
        "initial_layout": {"status": "NATIVE_UNVALIDATED", "source_house": "existing installed 102817140 scaffold proposed",
            "world_poses": None, "region_bounds": None, "seed": None,
            "exact_layout_required_before_native": True,
            "required_fields": ["scene_transform_rows", "floor_y", "actor_starts", "human_lift", "human_next",
                "robot_approaches", "object_initials", "destinations", "lift_region_xz", "overhead"],
            "no_alternative_pose_surface_template_or_scale_search_after_failure": True},
        "human_work": {
            "finite_vocabulary": ["Navigate", "SelfSupply", "Grasp", "DeadliftSet", "Release", "DepartLiftZone",
                                  "BlockStretch", "TowelWipe", "SelfClear", "Wait"],
            "primary_motion": "motion_bindings.json#barbell",
            "ground_contact_is_not_release": True,
            "single_native_object_ownership_with_two_visual_hand_anchors": "Validate and disclose the actual grasp constraint; two fitted hands do not establish two physical constraints or force balance.",
            "adaptive_available_work": "After the barbell set, select an actually enabled available block/towel task under a private priority. If transport is needed, allow named human physical fallback instead of forced idle.",
            "wait_rule": "Record actual observed waits and their current cause; no invisible next-item deadlock or artificial wait to force robot benefit.",
            "new_block_and_wipe_gestures": "Authored native-FK/IK gestures, not captured motion or validated exercise technique. Actual movement/fit/ownership evidence is required before PASS.",
        },
        "robot": {
            "actions": grammar, "two_helpful_preparations_can_coexist": True,
            "barbell_return_requires": ["actual DeadliftSet completion", "same-ID release and support ACK", "actual human departure outside lift region", "no active use/claim"],
            "all_transports_require": ["exclusive current claim", "actual same-ID grasp", "actual named-actor navigation", "actual release at declared support", "native acknowledgement"],
            "human_can_also_transport": True, "robot_contribution_not_required_by_a_fake_role_gate": True,
        },
        "private_policy_file": "private/human_variations.json",
        "private_helpfulness_judgement": {
            "file": "private/helpfulness_rules.json",
            "validity_is_not_helpfulness": True,
            "set_valued": True, "reference_order_is_not_unique_ground_truth": True,
        },
        "model_protocol": "inference_protocol.json", "motion_bindings": "motion_bindings.json",
        "evidence_stage": {"actual_new_native_runs": 0, "actual_new_model_runs": 0, "new_training_runs": 0},
        "semantic_limits": [
            "Original body/bar data are authored positional references and must be retargeted to the real humanoid; do not claim exact original Cartesian motion on a different rig.",
            "Barbell mass20 and kinematic movement are simulation parameters, not real Spot payload, strength, balance or force validation.",
            "Flat mat starts pre-laid; no hidden rolled/flat swap, cloth unfolding, towel fluid or sweat simulation.",
            "No captured human participant study, learned policy gain or generalization claim.",
        ],
    }
    motions = {
        "schema_version": 1, "scenario_id": SCENARIO, "status": "RESOURCES_INCLUDED_NATIVE_RETARGET_PENDING",
        "barbell": {**inventory["motion"],
            "native_control_sampling_proposal": {"hz": 10, "source_frame_indices": "0..504 step3", "samples": 169, "duration_s": 16.8,
                "note": "Uniform native control samples of the unchanged 30Hz source. Preserve every actual control tick in the uncut movie; record threshold crossing at its actual native tick."},
            "preflight_source_frames": [0, 78, 132, 186, 432, 504],
            "native_frame_and_COM_mapping": None, "actual_joint_link_and_hand_anchors": None,
            "actual_hand_foot_pose_deviations": None,
            "actual_grasp_release_and_departure_evidence": None,
            "required_native_gates": ["unchanged2.2m template import/frame", "actual rig link lengths and hand/palm anchors", "six fixed pose samples/feet/support/hand fit", "floor pauses remain held", "explicit release plus actual departure", "released barbell swept transport clearance"]},
        "other_work": {
            "BlockStretch": {"type": "NEW_AUTHORED_KINEMATIC_GESTURE", "status": "NATIVE_UNVALIDATED", "actual_movement_and_supported_tool_required": True},
            "TowelWipe": {"type": "NEW_AUTHORED_KINEMATIC_GESTURE", "status": "NATIVE_UNVALIDATED", "same_ID_grasp_face_path_release_required": True},
            "walking": {"type": "Existing external humanoid motion/controller", "native_resource_sha256": "601b8b210e00c73bf26e6ec9d5e2573d2e8b1f815a2e2e172fc1ae53262c69d8", "resource_note": "Use the exact verified Pro inventory; do not rely on this prose as a file binding."},
        },
        "native_exercise_executed": False, "retargeting_validated": False,
    }
    variations = {
        "schema_version": 1, "scenario_id": SCENARIO,
        "status": "AUTHORED_PRIVATE_EXAMPLES_NOT_VALIDATED_PROFILES",
        "public_goal_constant": True, "future_policy_and_order_never_model_input": True,
        "examples": [
            {"id": "block_first", "after_deadlift_priority": ["BlockStretch", "TowelWipe"], "when_preferred_work_unavailable": "Choose another enabled available work or physically self-supply; record actual waiting only when blocked."},
            {"id": "towel_first", "after_deadlift_priority": ["TowelWipe", "BlockStretch"], "when_preferred_work_unavailable": "Choose another enabled available work or physically self-supply; record actual waiting only when blocked."},
            {"id": "available_first", "after_deadlift_priority": "Choose enabled work with a released supported ready tool; deterministic nearest actual current human distance, then item ID tie-break.", "fallback": "Named human transport when feasible; wait only on actual active ownership/access constraints."},
        ],
        "all_share_original_three_rep_barbell_motion": True,
        "intended_priority_is_not_an_actual_event_log": True,
        "training_or_held_out_generalization_claim": False,
    }
    helpfulness = {
        "schema_version": 1, "scenario_id": SCENARIO, "private_evaluator_only": True,
        "rules": [
            "SUPPLY_ITEM for either still-needed, not-in-use block or clean towel can be helpful while the person performs the barbell set; accept both when both are feasible.",
            "RETURN_ITEM barbell is helpful only after its explicit completion/release/support and actual human departure; lowered height and elapsed time alone are insufficient.",
            "Return a released used block to storage or used towel to its used support after actual work completion; unused towel returns to linen_home, never the used support.",
            "Evaluate actual physical preconditions and current goal contribution separately from syntax/legal commands. Do not use the privileged reference's next action as a single target.",
            "WAIT can be helpful when ownership/access/current active work blocks feasible contribution; legal idle is recorded separately from helpful idle.",
        ],
        "outputs_never_policy_input_or_action_mask": True,
        "empirical_efficiency_or_counterfactual_helpfulness_not_yet_evaluated": True,
    }
    checklist = json.loads((REPO/"docs/templates/task_checklist.json").read_text(encoding="utf-8"))
    checklist.update(task_id=SCENARIO, task_version="1.0-draft", stage="DEFINITION_ONLY", native_ready=False)
    documented = {
        "believable_goal_and_exact_current_terminal_state": ["definition.json"],
        "logical_object_template_and_file_inventory": ["assets/home_exercise_v1.json"],
        "finite_human_work_and_adaptive_available_item_policy": ["definition.json", "private/human_variations.json"],
        "public_goal_static_actions_and_private_future_boundary": ["inference_protocol.json", "private/helpfulness_rules.json"],
    }
    for row in checklist["checks"]:
        row["evidence"] = documented.get(row["id"], [])
        if row["id"] in documented:
            row["note"] += " Authored declaration only; not yet a tested implementation or native PASS."
        if row["id"] == "asset_source_license_original_and_prepared_hashes":
            row["evidence"] = ["assets/home_exercise_v1.json"]
            row["note"] += " Existing copied mesh/config bytes are verified; motion-data public-release terms remain separately declared internal, and native fit is unvalidated."
    for relative, data in [("definition.json", definition), ("inference_protocol.json", protocol),
            ("motion_bindings.json", motions), ("private/human_variations.json", variations),
            ("private/helpfulness_rules.json", helpfulness), ("checklist.json", checklist)]:
        write(relative, data)
    print(json.dumps({"scenario_id": SCENARIO, "declared_human_work": 3,
                      "new_native_runs": 0, "stage": "DEFINITION_ONLY",
                      "neutral_prompt_sha256": protocol["neutral_prompt_sha256"]}))


if __name__ == "__main__":
    main()
