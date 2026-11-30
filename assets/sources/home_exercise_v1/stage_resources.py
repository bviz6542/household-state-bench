"""Stage only existing exercise resources, preserving original bytes and rights.

Run with --source-hri pointing at the original local research workspace.
No simulator, model, motion generation or source numerical audit is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct


REPO = Path(__file__).resolve().parents[3]
SCENARIO = "home_exercise_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_exact(source, destination, expected=None):
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("Original resource hash differs: " + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError("Refusing to overwrite different resource: " + str(destination))
    else:
        with destination.open("xb") as stream:
            stream.write(data)
    return {"path": destination.relative_to(REPO).as_posix(),
            "sha256": digest, "size_bytes": len(data)}


def write_json(path, record):
    raw = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Existing declaration differs; version deliberately: " + str(path))
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)


def glb_external_uris(path):
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<III", data)
    if magic != 0x46546C67 or version != 2 or total != len(data):
        raise ValueError("Not an intact GLB2 resource")
    size, kind = struct.unpack_from("<II", data, 12)
    if kind != 0x4E4F534A:
        raise ValueError("GLB lacks its JSON chunk")
    doc = json.loads(data[20:20+size].decode("utf-8"))
    return [entry["uri"] for group in ("buffers", "images")
            for entry in doc.get(group, [])
            if "uri" in entry and not entry["uri"].startswith("data:")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hri", required=True, type=Path)
    args = parser.parse_args(argv)
    source = args.source_hri.resolve()
    payload = REPO / "assets/payloads" / SCENARIO
    provenance = REPO / "assets/sources" / SCENARIO
    bar = source / "artifacts/home_workout_barbell_deadlift_v1"
    equipment = source / "artifacts/home_workout_equipment_v1/bundle/home_workout_equipment_v1"
    workout = source / "artifacts/home_workout_assets_v2/bundle/home_workout_resources_v2"
    specifications = [
        ("barbell", "바벨", bar/"objects/barbell", "mesh.glb", "barbell.object_config.json",
         "a822f197ec1198e14a3061eda2901aa806cf21012830933895ae06ad3d1b7e9a",
         "46b5a90b754b3c4565235de75bcf0197cc6836520037920c6ee172f3e85eee79",
         [0.44999998807907104, 0.44999998807907104, 2.200000047683716],
         bar/"source_records/barbell/LICENSE.txt", "lift_zone", "equipment_storage"),
        ("yoga_block", "요가 블록", equipment/"objects/yoga_block", "yoga_block.glb", "yoga_block.object_config.json",
         "df1c308bd314497840e45690080545f9baadf17fe81d0eef926a61bf29d13893",
         "29a2de8c4f6e2c4fd060e25713150d69f015110981adb78db4ff088ab3eaa1c8",
         [0.23000000417232513, 0.07500000298023224, 0.15000000596046448],
         equipment/"objects/yoga_block/LICENSE.txt", "equipment_storage", "equipment_storage"),
        ("yoga_mat", "펼친 요가 매트", workout/"objects/yoga_mat_flat", "yoga_mat_flat.glb", "yoga_mat_flat.object_config.json",
         "10dc0ae19846b10bafad65633a6c7e72b585c898a87287feb48478e4bdf33674",
         "9ad991e81309d0463c25b673f7db08ea869c9b6ae98b7e54fbcc936d2aec750a",
         [0.6000000238418579, 0.006000000052154064, 1.7999999523162842],
         workout/"objects/yoga_mat_flat/LICENSE.txt", "next_station", "next_station"),
    ]
    records = []
    preserved = []
    for key, label, original, mesh_name, config_name, mesh_hash, config_hash, extents, license_path, initial, final in specifications:
        mesh = copy_exact(original/mesh_name, payload/"objects"/key/mesh_name, mesh_hash)
        config = copy_exact(original/config_name, payload/"objects"/key/config_name, config_hash)
        license_record = copy_exact(license_path, provenance/key/"LICENSE.txt")
        if glb_external_uris(REPO/mesh["path"]):
            raise ValueError("Unexpected external texture/buffer dependencies")
        source_record = {
            "id": key, "source_type": "existing_project_original_procedural_geometry",
            "source_url": None, "license": "CC0-1.0", "license_file": license_record,
            "original_hri_relative_directory": original.relative_to(source).as_posix(),
            "original_and_prepared_bytes_equal": True,
            "mesh": mesh, "object_config": config,
            "changes_in_this_stage": [], "resized": False,
            "CPU_mesh_extents_xyz_m": extents,
            "native_frame_support_reach_or_carry_validated": False,
        }
        record_path = provenance/(key+".json")
        write_json(record_path, source_record)
        records.append({
            "id": key, "key": key, "label_ko": label,
            "kind": "fixed_context" if key == "yoga_mat" else "movable_equipment",
            "mesh": mesh["path"], "object_config": config["path"],
            "source_record": record_path.relative_to(REPO).as_posix(),
            "mesh_sha256": mesh["sha256"], "mesh_bytes": mesh["size_bytes"],
            "config_sha256": config["sha256"], "config_bytes": config["size_bytes"],
            "extents_xyz_m": extents, "extents_basis": "prepared CPU mesh axes; not native body frame",
            "license": "CC0-1.0", "initial_station": initial, "final_station": final,
            "native_validated_for_this_scenario": False,
        })
    family = json.loads((REPO/"assets/family_travel_packing_v2.json").read_text(encoding="utf-8"))
    towel = next(item for item in family["assets"] if item["id"] == "hand_towel")
    towel_source = json.loads((REPO/towel["source_record"]).read_text(encoding="utf-8"))
    if sha(REPO/towel["mesh"]) != "0f1b8844004be5b2c578abf895c0f1129379dc203bd0944d760559d1095db131":
        raise ValueError("Shared towel is not the previously selected workout towel")
    if sha(REPO/towel["object_config"]) != towel["config_sha256"]:
        raise ValueError("Shared towel configuration differs from its inventory")
    records.append({
        **{field: towel[field] for field in ("id", "key", "mesh", "object_config", "source_record",
                                            "mesh_sha256", "mesh_bytes", "config_sha256", "config_bytes")},
        "license": {"spdx": "CC-BY-4.0", "name": towel_source["metadata"]["license_name"],
                    "url": towel_source["metadata"]["license_url"],
                    "attribution": "GoogleResearch / Google Scanned Objects",
                    "evidence": towel_source["source_license_evidence"]},
        "label_ko": "운동용 손수건", "kind": "movable_equipment",
        "extents_xyz_m": [0.18188200145959854, 0.051164998885724344, 0.21248900145292282],
        "extents_basis": "prepared CPU mesh axes; not native body frame",
        "initial_station": "linen_home", "final_station": "used_towel_home",
        "shared_resource_reused_without_duplicate_mesh": True,
        "cloth_or_real_wiping_physics": False, "native_validated_for_this_scenario": False,
    })
    motion = copy_exact(bar/"authored_motion/barbell_deadlift_positions.npz",
                        payload/"motions/barbell_deadlift_positions.npz",
                        "e33ff74a85830b93988446937391e1fc4edddd1e2c82f63efada82736ef722e3")
    for old, new in [
        (bar/"authored_motion/manifest.json", provenance/"motion_original/manifest.json"),
        (bar/"independent_audit.json", provenance/"motion_original/historical_CPU_audit.json"),
        (bar/"objects/barbell/geometry_spec.json", provenance/"barbell/geometry_spec.json"),
        (bar/"source_records/barbell/receipt.json", provenance/"barbell/original_receipt.json"),
        (bar/"bundle/home_workout_barbell_deadlift_reference_v1/tools/build_barbell_asset_v1.py", provenance/"barbell/build_barbell_asset_v1.py"),
        (bar/"bundle/home_workout_barbell_deadlift_reference_v1/tools/build_barbell_deadlift_motion_v1.py", provenance/"motion_original/build_barbell_deadlift_motion_v1.py"),
        (equipment/"objects/yoga_block/receipt.json", provenance/"yoga_block/original_receipt.json"),
        (equipment/"objects/yoga_block/build_yoga_block.py", provenance/"yoga_block/build_yoga_block.py"),
        (workout/"objects/yoga_mat_flat/yoga_mat_flat_receipt.json", provenance/"yoga_mat/original_receipt.json"),
    ]:
        preserved.append(copy_exact(old, new))
    inventory = {
        "schema_version": 1, "scenario_id": SCENARIO,
        "status": "EXISTING_RESOURCE_BYTES_STAGED_NATIVE_FIT_PENDING",
        "logical_movable_objects": 3, "logical_fixed_context_objects": 1,
        "unique_meshes": 4, "new_meshes_copied": 3, "shared_meshes_reused": 1,
        "assets": records, "motion": {
            **motion, "type": "PROJECT_AUTHORED_KINEMATIC_REFERENCE_NOT_MOCAP",
            "frames": 505, "fps": 30, "duration_seconds": 16.8, "repetitions": 3,
            "license": "LicenseRef-Project-Authored-Internal",
            "license_note": "Existing project-authored data retained in the same private research project. No separate motion-data public-release license was declared in the original resource; do not infer CC0 from the barbell mesh license.",
            "source_axes": {"up": "+Y", "forward": "+X", "bar_shaft": "+/-Z"},
            "native_retargeting_validated": False,
            "original_data_regenerated_or_numerically_reaudited": False,
        },
        "preserved_source_records": preserved,
        "new_native_model_or_training_runs": 0,
        "resource_identity_is_not_native_support_or_reference_evidence": True,
    }
    write_json(REPO/"assets/home_exercise_v1.json", inventory)
    print(json.dumps({"status": inventory["status"], "new_meshes_copied": 3,
                      "shared_towel_reused": True, "original_motion_sha256": motion["sha256"]}))


if __name__ == "__main__":
    main()
