"""Create a small original loaded-barbell GLB; no external models or simulator."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / '.asset_cpu_runtime'))
import trimesh

ROOT = PROJECT / 'artifacts/home_workout_barbell_deadlift_v1'
OBJECT = ROOT / 'objects/barbell'
SOURCE = ROOT / 'source_records/barbell'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    OBJECT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    if (OBJECT / 'mesh.glb').exists():
        raise FileExistsError('Preserve existing generated asset; choose a new version to rebuild.')
    scene = trimesh.Scene()
    parts = []

    def cylinder(name, radius, length, z, color, metallic, roughness):
        # Trimesh cylinders start along Z: the bar extends left/right in Z.
        mesh = trimesh.creation.cylinder(radius=radius, height=length, sections=64)
        mesh.apply_translation([0., .225, z])
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=name, baseColorFactor=color, metallicFactor=metallic,
            roughnessFactor=roughness, doubleSided=False))
        scene.add_geometry(mesh, node_name=name, geom_name=name)
        parts.append(dict(name=name, primitive='cylinder', axis='+Z', radius_m=radius,
                          length_m=length, center_xyz_m=[0., .225, z]))

    cylinder('steel_shaft', .014, 2.20, 0., [188, 198, 207, 255], .92, .27)
    for sign, side in ((-1, 'left'), (1, 'right')):
        cylinder(side + '_sleeve', .025, .38, sign*.86, [140, 150, 162, 255], .88, .25)
        cylinder(side + '_inner_plate', .225, .080, sign*.76, [35, 40, 45, 255], .12, .75)
        cylinder(side + '_outer_plate', .225, .045, sign*.8425, [46, 51, 57, 255], .12, .73)
        cylinder(side + '_plate_hub', .060, .008, sign*.869, [126, 137, 149, 255], .80, .31)
        cylinder(side + '_collar', .037, .035, sign*.900, [183, 189, 194, 255], .80, .25)

    mesh_path = OBJECT / 'mesh.glb'
    mesh_path.write_bytes(scene.export(file_type='glb'))
    loaded = trimesh.load(mesh_path, force='scene')
    geometries = list(loaded.geometry.values())
    bounds = np.array(loaded.bounds)
    expected_bounds = np.array([[-.225, 0., -1.10], [.225, .450, 1.10]])
    finite = all(np.isfinite(g.vertices).all() and np.isfinite(g.faces).all() for g in geometries)
    assert finite and np.allclose(bounds, expected_bounds, atol=1e-6)
    assert len(geometries) == len(parts) == 11
    assert all(g.is_watertight for g in geometries)
    grips = [[0., .225, -.30], [0., .225, .30]]
    config = dict(render_asset='mesh.glb', collision_asset='mesh.glb', scale=[1, 1, 1],
                  up=[0, 1, 0], front=[1, 0, 0], requires_lighting=True, mass=20,
                  COM=[0, 0, 0])
    config_path = OBJECT / 'barbell.object_config.json'
    write(config_path, config)
    geometry = dict(schema='authored_barbell_geometry_v1', units='metres',
        source_type='procedural_original', license='CC0-1.0',
        origin='Floor-aligned author origin; shaft axis along Z at Y=0.225 m.',
        dimensions_note='Author-selected visual design, not certified equipment dimensions or a measured product.',
        shaft_axis='+Z', shaft_center_y_m=.225, total_length_m=2.20,
        maximum_plate_diameter_m=.450, parts=parts,
        left_grip_xyz_m=grips[0], right_grip_xyz_m=grips[1], grip_separation_m=.60,
        grip_note='Geometric reference on the shaft axis; wrist orientation and actual native-hand contact remain to fit.',
        independently_movable_parts=False, plate_changes_or_rack_articulation=False)
    write(OBJECT / 'geometry_spec.json', geometry)
    (SOURCE / 'LICENSE.txt').write_text(
        'CC0 1.0 Universal\n\nThe original procedural barbell mesh and geometry definition created '
        'for this project are dedicated to the public domain under CC0 1.0.\n'
        'https://creativecommons.org/publicdomain/zero/1.0/\n'
        'No third-party mesh, texture, scan or brand likeness is incorporated.\n', encoding='utf-8')
    (SOURCE / 'README.txt').write_text(
        'ORIGINAL PROCEDURAL BARBELL v1\n\n'
        'Created from 11 smooth cylinder primitives using trimesh. Silver shaft, sleeves, '
        'two dark circular plates on each side, metallic hubs and collars. '
        'It is a single rigid visual/kinematic loaded-barbell object.\n'
        'All dimensions are author choices; no product, certified standard or physical load is claimed. '
        'The config mass of 20 kg is a simulation placeholder, not a mass inferred from visual plate sizes.\n'
        'The author origin is at floor level. Both grip markers lie on the shaft centerline, '
        '0.60 m apart. No native Habitat import, grasp, exercise, collision behavior or training '
        'was executed during this CPU resource creation.\n'
        'Regenerate using tools/build_barbell_asset_v1.py in the project. Existing equipment packs are preserved.\n',
        encoding='utf-8')
    receipt = dict(schema='authored_barbell_asset_receipt_v1', source_type='procedural_original',
        source_url=None, license='CC0-1.0', mesh='objects/barbell/mesh.glb',
        mesh_bytes=mesh_path.stat().st_size, mesh_sha256=sha(mesh_path),
        config='objects/barbell/barbell.object_config.json', config_sha256=sha(config_path),
        bounds_xyz_m=bounds.tolist(), extents_xyz_m=(bounds[1]-bounds[0]).tolist(),
        all_geometry_finite=finite, component_count=len(geometries),
        triangle_count=sum(len(g.faces) for g in geometries), all_components_watertight=True,
        expected_bounds_match=True, floor_min_y_m=float(bounds[0, 1]),
        grip_anchors_local_m=grips, grip_on_shaft_axis=True, grip_separation_m=.60,
        native_import_verified=False, native_hand_fit_verified=False,
        native_exercise_executed=False, configured_mass_kg=20,
        mass_note='Author-selected simulation placeholder, not physical load validation.',
        generation_device='CPU', gpu_runs=0)
    write(SOURCE / 'receipt.json', receipt)
    spec = dict(schema='home_workout_barbell_deadlift_design_v1',
        exercise_id='two_hand_barbell_deadlift', label_ko='바벨 데드리프트',
        selected_as_primary_equipment_exercise=True,
        supersedes_design_binding='home_workout_deadlift_v1:two_hand_single_kettlebell_deadlift',
        status='design_and_authored_resource_not_Habitat_applied',
        implementation_complete=False, native_exercise_executed=False,
        motion_retargeting_complete=False, training_runs=0,
        asset=dict(key='barbell', mesh='objects/barbell/mesh.glb',
            object_config='objects/barbell/barbell.object_config.json',
            receipt='source_records/barbell/receipt.json', source_type='procedural_original',
            license='CC0-1.0', mesh_sha256=sha(mesh_path),
            extents_xyz_m=(bounds[1]-bounds[0]).tolist(), up_axis='Y',
            shaft_axis='Z', grounded_min_y_m=0., grip_anchors_local_m=grips,
            native_import_verified=False, native_grip_fit_verified=False),
        kettlebell_required=False, barbell_required=True,
        motion_binding=dict(source_type='authored_kinematic_reference', captured_mocap=False,
            authored_reference='authored_motion/manifest.json',
            status='root_agent_will_supply_authored_barbell_reference',
            body_path='Preserve the approved fixed-feet pelvis/torso/leg trajectory from the kettlebell reference.',
            grip_adaptation='Use a 0.60 m separated two-hand barbell grip instead of the narrow kettlebell handle.',
            repetitions=3, habitat_native_execution=False, biomechanical_form_validated=False),
        flow=[
            dict(stage='robot_prepare', actor='robot', action='Prepare barbell at exercise floor mark before use.',
                 completion='Future native placement and release check, not a timer alone.'),
            dict(stage='human_approach_and_grasp', actor='human',
                 action='Approach, hinge and acquire the same barbell with the widened two-hand pose.',
                 completion='Future native ownership plus fitted two-hand geometry.'),
            dict(stage='rise_and_lower', actor='human',
                 action='Perform three visible lift/lower repetitions; retain ownership during lowered pauses.',
                 completion='Authored repetition completion; not a force or clinical form test.'),
            dict(stage='place_release_and_leave', actor='human',
                 action='Place barbell on the floor, release and leave the exercise working zone.',
                 completion='Actual release and observed departure are both required in future controller.'),
            dict(stage='robot_retrieve', actor='robot',
                 action='Retrieve only after human release and departure.',
                 completion='Future native transport acknowledgment; carrying feasibility is untested.')],
        usage_protection=dict(
            retrieval_requires_both=['human ownership released', 'human outside working zone'],
            lowered_pause_is_not_release=True,
            parallel_robot_opportunity='Prepare another existing item away from the occupied exercise zone.'),
        scope_notes=[
            'New equipment and authored reference resources only; no native workout controller or exercise run.',
            'A single rigid loaded barbell is supplied; no rack, bench, plate removal, contact-force or lifting-load simulation.',
            'Existing workout assets and previous motion references are preserved.'])
    write(ROOT / 'exercise_spec.json', spec)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
