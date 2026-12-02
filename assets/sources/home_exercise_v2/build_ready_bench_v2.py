"""One explicit exercise prep-bench authoring revision, CPU only.

No parameter search, Habitat import, scene initialization, or motion fitting.
The previous floor-pad payload and layout are immutable inputs.  Reproduction
must use a fresh checkout/output: refuse to overwrite this revision's outputs.
"""
from pathlib import Path
import copy
import hashlib
import json
import shutil

from build_assets import REPO, SOURCE, PAYLOAD, box, geometry, save, sha


def main():
    manifest_path = REPO/'assets/home_exercise_v2.json'
    old_layout_path = REPO/'benchmark/scenarios/home_exercise_v2/layout_candidate.json'
    new_layout_path = old_layout_path.with_name('layout_candidate_v2.json')
    receipt_path = SOURCE/'ready_bench_v2_design_receipt.json'
    archive = REPO/'build/exercise-session-v2/archive/before_ready_bench_v2'
    if receipt_path.exists() or new_layout_path.exists() or archive.exists():
        raise FileExistsError('Preserve prior authoring; do not repeat this builder')
    previous = [manifest_path, old_layout_path,
        SOURCE/'CPU_geometry_layout_checks.json', SOURCE/'CPU_final_metadata_consistency.json',
        SOURCE/'CPU_kettle_mapper_compatibility.json', SOURCE/'CPU_kettle_final_metadata.json',
        SOURCE/'files_manifest_v2.json', SOURCE/'ready_equipment_pad_receipt.json']
    archive.mkdir(parents=True)
    archived = []
    for path in previous:
        target = archive/path.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        assert sha(path) == sha(target)
        archived.append(dict(path=path.relative_to(REPO).as_posix(), sha256=sha(path)))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    candidate = json.loads(old_layout_path.read_text(encoding='utf-8'))
    old_fixture = copy.deepcopy(next(r for r in manifest['assets'] if r['id']=='ready_equipment_pad'))
    # A 55-cm flat top with visible legs, not a 55-cm solid pedestal.  Its
    # footprint deliberately stays the same as the old pad.
    parts = [box('flat_prep_bench_top', [.64,.055,1.40], [0,.5225,0], [.53,.34,.19,1])]
    for x in (-.2675,.2675):
        for z in (-.6475,.6475):
            parts.append(box('support_leg', [.055,.495,.055], [x,.2475,z], [.18,.20,.23,1]))
    record = geometry('ready_equipment_bench_v2', parts, mass=18,
        purpose='Waist-low preparation bench beside the mat; current use lease still determines whether equipment may be cleared.',
        support=[dict(id='ready_top',top_local_y_m=.55,min_xz=[-.30,-.68],max_xz=[.30,.68])])
    record.update(id='ready_equipment_pad', asset_variant='ready_equipment_bench_v2',
        label_ko='운동 준비 벤치', previous_variant_preserved=old_fixture,
        logical_alias_retained_for_runtime_compatibility=True,
        source_record='assets/sources/home_exercise_v2/ready_equipment_bench_v2_receipt.json')
    for i,row in enumerate(manifest['assets']):
        if row['id']=='ready_equipment_pad':manifest['assets'][i]=record
    manifest['active_layout_candidate']='benchmark/scenarios/home_exercise_v2/layout_candidate_v2.json'
    manifest['bench_revision']=dict(height_m=.55, old_floor_pad_preserved=True,
        native_geometry_reach_and_routes_verified=False,
        design_receipt='assets/sources/home_exercise_v2/ready_bench_v2_design_receipt.json')
    save(manifest_path,manifest)
    floor=candidate['floor_y_reference']; top=floor+.55
    fixture=candidate['fixtures']['ready_equipment_pad']
    fixture.update(asset_variant='ready_equipment_bench_v2',
        support_top_world_y_m=top,front_approach_x=-3.4,back_approach_x=-4.65,
        front_approach_side='robot east (+X)',back_approach_side='human west (-X)')
    fixture['pose']['position']=[-4.05,floor,-.90]
    slots={'dumbbell':-1.35,'kettlebell':-.95,'hand_towel':-.60,'water_bottle':-.30}
    candidate['human_pickup_stances']={}
    for key,z in slots.items():
        candidate['objects'][key]['staging']['position']=[-4.10,top,z]
        candidate['human_pickup_stances'][key]=dict(position=[-4.65,floor+.18,z],yaw=0,
            declared_pelvis_drop_m=.24,declared_forward_torso_pitch_degrees=30,
            geometric_arm_bound_only_not_native_IK=True)
    for zone,z in [('curl_station',-1.35),('squat_station',-.95),('recovery_station',-.45)]:
        candidate['zones'][zone]['human']=[-4.65,floor+.18,z]
        candidate['zones'][zone]['robot']=[-3.4,floor+.18,z]
    for work,key in [('ArmCurl','dumbbell'),('GobletSquat','kettlebell'),('TowelWipe','hand_towel'),('DrinkWater','water_bottle')]:
        candidate['human_workstations'][work]=dict(position=[-4.65,floor+.18,slots[key]],yaw=0)
    candidate['authoring_revision']='READY_BENCH_HEIGHT_AND_SIDE_POSITION_V2'
    candidate['previous_layout_preserved']=old_layout_path.relative_to(REPO).as_posix()
    candidate['bench_design_receipt']=receipt_path.relative_to(REPO).as_posix()
    candidate['known_pending']=[
        'Measured house furniture, fixture-foot support and navmesh at the new bench position.',
        'Actual native V3 full-body pickup/work fit and current same-ID grasp/release.',
        'Body/capsule, equipment sweep and full2.2m barbell transport clearances.',
        'All current released object-support bindings and open-basket collision.',
        'Rendering, three camera framing and uncut full-session execution.']
    save(new_layout_path,candidate)
    save(receipt_path,dict(status='EXPLICIT_SINGLE_BENCH_AUTHORING_CANDIDATE_NATIVE_PENDING',
        builder_sha256=sha(Path(__file__)),archived_previous=archived,
        old_pad_payload_retained_without_edits=True,
        previous_layout_sha256=sha(old_layout_path),new_layout_sha256=sha(new_layout_path),
        active_manifest_sha256=sha(manifest_path),new_fixture=record,
        design=dict(top_local_y_m=.55,centre_xz=[-4.05,-.90],footprint_xz=[.64,1.40],
            human_approach_x=-4.65,robot_approach_x=-3.4,
            reason='Old .08m floor pad puts hand near .137m. One .55m bench and .24m pelvis-drop/30deg forward-hinge reach budget are based on saved actual native anatomy; relocate away from the mat forward-fold zone.'),
        no_height_surface_seed_search=True,execution=dict(native=0,model=0,GPU=0),
        native_collision_floor_support_fullbody_fit_or_transport='PENDING'))
    print(json.dumps(dict(status='NEW_BENCH_FILES_AUTHORED_CPU_ONLY',new_layout=str(new_layout_path),
        receipt=str(receipt_path)),indent=2))


if __name__=='__main__':main()
