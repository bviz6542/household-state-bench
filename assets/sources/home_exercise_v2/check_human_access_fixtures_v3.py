"""New three fixtures and all declared actor approach endpoints, CPU only."""
from pathlib import Path
import json
import hashlib
import math

from validate_cpu_assets import collision_triangles,highest_vertical_hit

ROOT=Path(__file__).resolve().parents[3]
SOURCE=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    out=SOURCE/'CPU_human_access_fixtures_v3_checks.json'
    if out.exists():raise FileExistsError('Preserve the completed author check')
    layout_path=ROOT/'benchmark/scenarios/home_exercise_v2/layout_candidate_v3.json'
    manifest_path=ROOT/'assets/home_exercise_v2.json'
    layout=read(layout_path);rows={r['id']:r for r in read(manifest_path)['assets']}
    bounds={};rays=[]
    changed=('barbell_rack','equipment_rack','used_towel_basket')
    for key,fixture in layout['fixtures'].items():
        c=fixture['pose']['position'];e=rows[key]['extents_xyz_m']
        bounds[key]=[[c[0]-e[0]/2,c[1],c[2]-e[2]/2],[c[0]+e[0]/2,c[1]+e[1],c[2]+e[2]/2]]
        if key not in changed:continue
        record=rows[key]
        for field,digest in [('mesh','mesh_sha256'),('object_config','config_sha256'),('collision_asset','collision_sha256')]:
            assert sha(ROOT/record[field])==record[digest]
        vertices,triangles=collision_triangles(ROOT/record['collision_asset'])
        observed=[[min(v[i]for v in vertices)for i in range(3)],[max(v[i]for v in vertices)for i in range(3)]]
        assert max(abs(observed[j][i]-record['bounds_xyz_m'][j][i])for j in (0,1)for i in range(3))<1e-7
        surface=record['support_surfaces'][0]
        assert abs(c[1]+surface['top_local_y_m']-fixture['support_top_world_y_m'])<1e-9
        for x in (surface['min_xz'][0],0.,surface['max_xz'][0]):
            for z in (surface['min_xz'][1],0.,surface['max_xz'][1]):
                hit=highest_vertical_hit(triangles,x,z)
                assert hit is not None and abs(hit-surface['top_local_y_m'])<1e-7,(key,x,z,hit)
                rays.append(dict(fixture=key,local_xz=[x,z],highest_triangle_y=hit))
    endpoint_rows=[];collisions=[]
    for zone,row in layout['zones'].items():
        for actor,radius in [('human',.22),('robot',.30)]:
            p=row[actor]
            if p is None:continue
            gaps={}
            for key,(low,high)in bounds.items():
                # Conservative square/capsule-envelope endpoint test matching
                # the route planner's inflated X/Z obstacle boxes.
                gap=max(low[0]-p[0],p[0]-high[0],low[2]-p[2],p[2]-high[2])-radius
                gaps[key]=gap
                if gap < -1e-9:collisions.append(dict(zone=zone,actor=actor,fixture=key,gap_m=gap))
            endpoint_rows.append(dict(zone=zone,actor=actor,point=p,radius_m=radius,
                minimum_inflated_AABB_gap_m=min(gaps.values()),gaps_by_fixture_m=gaps))
    assert not collisions,collisions
    footprint_rows=[]
    for key in ('barbell','dumbbell','kettlebell','hand_towel'):
        obj=layout['objects'][key]
        for phase in ('initial','home'):
            fixture=obj.get(phase+'_fixture',obj.get('home_fixture'))
            if fixture not in changed:continue
            p=obj[phase]['position'];record=rows[fixture];f=layout['fixtures'][fixture]
            s=record['support_surfaces'][0];e=rows[key]['extents_xyz_m'];c=f['pose']['position']
            assert abs(p[1]-f['support_top_world_y_m'])<1e-9
            margins=[]
            for i,axis in enumerate((0,2)):
                margins.extend([p[axis]-e[axis]/2-(c[axis]+s['min_xz'][i]),
                    c[axis]+s['max_xz'][i]-(p[axis]+e[axis]/2)])
            assert min(margins)>0,(key,phase,margins)
            footprint_rows.append(dict(object=key,phase=phase,fixture=fixture,minimum_planar_margin_m=min(margins)))
    # The elevated hamper's five interior rays must hit .45, not its .70 rim.
    basket=rows['used_towel_basket'];_,triangles=collision_triangles(ROOT/basket['collision_asset'])
    opening=[]
    for x,z in ((0,0),(-.12,-.12),(-.12,.12),(.12,-.12),(.12,.12)):
        hit=highest_vertical_hit(triangles,x,z);assert abs(hit-.45)<1e-7
        opening.append(dict(local_xz=[x,z],highest_collision_triangle_y=hit,rim_y=.70))
    report=dict(status='NEW_THREE_FIXTURE_GEOMETRY_AND_ALL_ACTOR_APPROACH_ENDPOINTS_CPU_PASS_NATIVE_PENDING',
        independent=False,source_sha256=sha(Path(__file__)),layout_sha256=sha(layout_path),manifest_sha256=sha(manifest_path),
        new_fixture_flat_support_rays=rays,actor_approaches_all_current_fixture_AABBs=endpoint_rows,
        actor_endpoint_collisions=collisions,new_source_and_home_footprints=footprint_rows,
        elevated_hamper_open_top_CPU_rays=opening,
        native_static_collision_opening_and_current_support='PENDING',
        continuous_route_fullbody_bar_sweep_and_over_rim_hamper_descent='PENDING',
        exact_V4_anatomical_reach='SEPARATE_MOTION_REVIEW_REQUIRED',
        no_surface_height_template_seed_search=True,numeric_pose_or_hand_gate_changes=False,
        execution=dict(native=0,model=0,GPU=0))
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],new_top_rays=len(rays),approach_endpoints=len(endpoint_rows),
        minimum_endpoint_gap_m=min(r['minimum_inflated_AABB_gap_m']for r in endpoint_rows),new_footprints=len(footprint_rows),
        report_sha256=sha(out)),indent=2))


if __name__=='__main__':main()
