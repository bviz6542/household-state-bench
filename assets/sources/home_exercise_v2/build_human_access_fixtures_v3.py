"""Single authoring revision from saved actual-arm bounds; no search/native."""
from pathlib import Path
import copy
import json
import shutil

from build_assets import REPO,SOURCE,box,geometry,save,sha


def main():
    manifest_path=REPO/'assets/home_exercise_v2.json'
    old_layout=REPO/'benchmark/scenarios/home_exercise_v2/layout_candidate_v2.json'
    new_layout=old_layout.with_name('layout_candidate_v3.json')
    receipt_path=SOURCE/'human_access_fixtures_v3_design_receipt.json'
    archive=REPO/'build/exercise-session-v2/archive/before_human_access_v3'
    if new_layout.exists()or receipt_path.exists()or archive.exists():raise FileExistsError('No authoring overwrite/retry')
    previous=[manifest_path,old_layout,REPO/'docs/exercise_session_assets_v2.md']
    previous+=sorted(SOURCE.glob('CPU*.json'))+sorted(SOURCE.glob('files_manifest*.json'))
    previous+= [SOURCE/(x+'_receipt.json')for x in ('barbell_rack','equipment_rack','used_towel_basket')]
    archived=[]
    for path in previous:
        target=archive/path.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);assert sha(path)==sha(target)
        archived.append(dict(path=path.relative_to(REPO).as_posix(),sha256=sha(path)))
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    candidate=json.loads(old_layout.read_text(encoding='utf-8'))
    oldrows={r['id']:copy.deepcopy(r)for r in manifest['assets']}
    wood=[.48,.32,.20,1];steel=[.19,.22,.25,1];pale=[.70,.78,.73,1]
    barparts=[box('raised_horizontal_bar_top',[.62,.055,2.4],[0,.3225,0],wood),
        box('back_stop',[.02,.10,2.4],[-.30,.40,0],steel)]
    barparts += [box('rack_leg',[.05,.295,.05],[x,.1475,z],steel)for x in (-.27,.27)for z in (-1.14,1.14)]
    bar=geometry('barbell_rack_access_v3',barparts,mass=28,
        purpose='Single .35m-height horizontal bar support, preserving2.2m source geometry; both actors may transport.',
        support=[dict(id='barbell_plinth',top_local_y_m=.35,min_xz=[-.25,-1.17],max_xz=[.25,1.17])])
    rackparts=[box('weight_shelf_top',[.56,.03,1.10],[0,.535,0],wood),
        box('rear_edge',[.025,.10,1.10],[-.2675,.60,0],steel)]
    rackparts += [box('rack_leg',[.04,.52,.04],[x,.26,z],steel)for x in (-.24,.24)for z in (-.49,.49)]
    rack=geometry('equipment_rack_access_v3',rackparts,mass=18,
        purpose='Single .55m-height source/home shelf with the same two source slots and unchanged prop geometry.',
        support=[dict(id='weight_shelf',top_local_y_m=.55,min_xz=[-.245,-.515],max_xz=[.245,.515])])
    basketparts=[box('elevated_inside_base',[.46,.035,.46],[0,.4325,0],pale),
        box('wall_left',[.025,.25,.46],[-.2175,.575,0],pale),box('wall_right',[.025,.25,.46],[.2175,.575,0],pale),
        box('wall_back',[.41,.25,.025],[0,.575,-.2175],pale),box('wall_front',[.41,.25,.025],[0,.575,.2175],pale)]
    basketparts += [box('hamper_leg',[.04,.415,.04],[x,.2075,z],steel)for x in (-.18,.18)for z in (-.18,.18)]
    basket=geometry('used_towel_hamper_access_v3',basketparts,mass=7,
        purpose='Elevated open-top used-towel hamper. Same footprint; insidebase .45/rim.70. Actual over-rim placement/collision pending.',
        support=[dict(id='basket_inside_bottom',top_local_y_m=.45,min_xz=[-.195,-.195],max_xz=[.195,.195],
            rim_top_local_y_m=.70,required_native_collision='STATIC concave triangle mesh; verify no convex hull closes opening')])
    generated={}
    for key,variant,label,row in [('barbell_rack','barbell_rack_access_v3','수평 바벨 받침',bar),
            ('equipment_rack','equipment_rack_access_v3','운동 기구 보관 선반',rack),
            ('used_towel_basket','used_towel_hamper_access_v3','사용 수건 수거함',basket)]:
        row.update(id=key,asset_variant=variant,label_ko=label,
            source_record='assets/sources/home_exercise_v2/'+variant+'_receipt.json',
            previous_variant_preserved=oldrows[key],logical_alias_retained_for_runtime_compatibility=True)
        generated[key]=row
    manifest['assets']=[generated.get(row['id'],row)for row in manifest['assets']]
    manifest['active_layout_candidate']=new_layout.relative_to(REPO).as_posix()
    manifest['human_access_revision']=dict(design_receipt=receipt_path.relative_to(REPO).as_posix(),
        one_explicit_fixture_and_approach_candidate=True,native_reach_collision_and_support_verified=False)
    floor=candidate['floor_y_reference'];ground=floor+.18
    heights={'barbell_rack':.35,'equipment_rack':.55,'used_towel_basket':.45}
    for key,height in heights.items():
        candidate['fixtures'][key].update(asset_variant=generated[key]['asset_variant'],support_top_world_y_m=floor+height)
    candidate['fixtures']['used_towel_basket']['rim_top_world_y_m']=floor+.70
    candidate['fixtures']['barbell_rack']['human_front_approach_x']=-5.69
    candidate['fixtures']['equipment_rack']['human_front_approach_x']=-5.70
    candidate['fixtures']['used_towel_basket'].pop('front_approach_x',None)
    candidate['fixtures']['used_towel_basket'].update(approach_side='+Z; east side is occupied by the refreshment table',
        actual_over_rim_placement_and_continuous_clearance='PENDING')
    for key,fixture in [('barbell','barbell_rack'),('dumbbell','equipment_rack'),('kettlebell','equipment_rack')]:
        for phase in ('initial','home'):candidate['objects'][key][phase]['position'][1]=floor+heights[fixture]
    candidate['objects']['hand_towel']['home']['position'][1]=floor+.45
    human={'barbell_storage':[-5.69,ground,-4.7],
        'dumbbell_storage':[-5.70,ground,-2.95],'kettlebell_storage':[-5.70,ground,-2.35],
        'clean_towel_home':[-5.78,ground,-.89],'bottle_home':[-5.42,ground,-.89],
        'used_towel_home':[-6.225,ground,-1.02]}
    for zone,point in human.items():candidate['zones'][zone]['human']=point
    candidate['zones']['used_towel_home']['robot']=[-6.225,ground,-.94]
    candidate['authoring_revision']='HUMAN_SHARED_TRANSPORT_STORAGE_HEIGHTS_AND_OPEN_APPROACH_V3'
    candidate['previous_layout_preserved']=old_layout.relative_to(REPO).as_posix()
    candidate['human_access_design_receipt']=receipt_path.relative_to(REPO).as_posix()
    candidate['known_pending'] += [
        'Exact V4 arm/leg/hand fit at every revised source/home approach, including original floor-bar pickup.',
        'Towel return must traverse over the .70m hamper rim before descending to .45m insidebase; a straight side-wall shortcut is not approved.']
    save(new_layout,candidate);save(manifest_path,manifest)
    save(receipt_path,dict(status='SINGLE_SHARED_HUMAN_ACCESS_AUTHORING_CANDIDATE_NATIVE_PENDING',
        builder_sha256=sha(Path(__file__)),archived_previous=archived,
        previous_manifest_sha256=sha(archive/manifest_path.relative_to(REPO)),previous_layout_sha256=sha(old_layout),
        active_manifest_sha256=sha(manifest_path),new_layout_sha256=sha(new_layout),generated=generated,
        unchanged_source_prop_geometry_scale_grip_and_scene=True,original_payloads_not_modified=True,
        single_declared_heights_m=heights,hamper_rim_local_y_m=.70,human_approaches=human,
        geometry_reason='Saved actual native-arm bounds showed old source/home reach impossible; previous east hamper approach also lies inside table footprint. Same one prescribed height design with open +Z approaches.',
        height_or_surface_or_seed_search=False,gate_tolerances_changed=False,
        native_ownership_collision_support_and_full_kinematic_fit='PENDING',execution=dict(native=0,model=0,GPU=0)))
    print(json.dumps(dict(status='V3_SHARED_ACCESS_FILES_AUTHORED_CPU_ONLY',layout=str(new_layout),
        layout_sha256=sha(new_layout),manifest_sha256=sha(manifest_path)),indent=2))


if __name__=='__main__':main()
