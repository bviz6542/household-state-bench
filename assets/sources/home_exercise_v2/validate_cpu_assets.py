"""Check actual staged CPU payloads and declared support footprints, no sim."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[3]


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def collision_triangles(path):
    vertices, triangles = [], []
    for line in path.read_text(encoding='utf-8').splitlines():
        words=line.split()
        if words and words[0]=='v':vertices.append(tuple(float(x)for x in words[1:4]))
        elif words and words[0]=='f':
            indices=[int(x.split('/')[0])-1 for x in words[1:]]
            assert len(indices)==3
            triangles.append(tuple(vertices[i]for i in indices))
    assert vertices and triangles and all(math.isfinite(x)for v in vertices for x in v)
    return vertices,triangles


def highest_vertical_hit(triangles,x,z):
    hits=[]
    for a,b,c in triangles:
        u=(b[0]-a[0],b[2]-a[2]);v=(c[0]-a[0],c[2]-a[2]);q=(x-a[0],z-a[2])
        det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1e-12:continue
        s=(q[0]*v[1]-q[1]*v[0])/det;t=(u[0]*q[1]-u[1]*q[0])/det
        if s>=-1e-7 and t>=-1e-7 and s+t<=1+1e-7:
            hits.append(a[1]+s*(b[1]-a[1])+t*(c[1]-a[1]))
    return max(hits)if hits else None


def overlap(a,b):return min(a[1],b[1])-max(a[0],b[0])>1e-7


def main():
    manifest=read(ROOT/'assets/home_exercise_v2.json')
    layout=read(ROOT/'benchmark/scenarios/home_exercise_v2/layout_candidate.json')
    rows={r['id']:r for r in manifest['assets']}
    tests=[]
    for row in rows.values():
        for field,hashfield in [('mesh','mesh_sha256'),('object_config','config_sha256')]:
            assert (ROOT/row[field]).is_file()
            assert sha(ROOT/row[field])==row[hashfield],row['id']
        config=read(ROOT/row['object_config']);folder=(ROOT/row['object_config']).parent
        for field in ['render_asset','collision_asset']:assert(folder/config[field]).is_file()
        assert config.get('scale',[1,1,1])==[1,1,1]
    tests.append(dict(check='all_runtime_payloads_present_hash_bound_and_scale1',passed=True,count=len(rows)))
    surface_rays=[]
    for key,fixture in layout['fixtures'].items():
        asset=rows[fixture['asset_id']]
        vertices,triangles=collision_triangles(ROOT/asset['collision_asset'])
        actual=[[min(v[i]for v in vertices)for i in range(3)],[max(v[i]for v in vertices)for i in range(3)]]
        assert max(abs(actual[j][i]-asset['bounds_xyz_m'][j][i])for i in range(3)for j in range(2))<1e-6
        surface=asset['support_surfaces'][0]
        for x in [surface['min_xz'][0],0,surface['max_xz'][0]]:
            for z in [surface['min_xz'][1],0,surface['max_xz'][1]]:
                y=highest_vertical_hit(triangles,x,z)
                assert y is not None and abs(y-surface['top_local_y_m'])<1e-6,(key,x,z,y)
                surface_rays.append(dict(fixture=key,origin_xz=[x,z],CPU_triangle_hit_y=y,expected_y=surface['top_local_y_m']))
    tests.append(dict(check='actual_OBJ_triangle_flat_support_patches',passed=True,rays=len(surface_rays)))
    _,bottle=collision_triangles(ROOT/rows['water_bottle']['collision_asset'])
    mouth_centre=highest_vertical_hit(bottle,0,0);rim=highest_vertical_hit(bottle,.0215,0)
    assert mouth_centre is not None and mouth_centre<.02
    assert rim is not None and abs(rim-.26)<1e-6
    tests.append(dict(check='open_bottle_mouth_not_a_closed_top',passed=True,centre_hit_y=mouth_centre,rim_hit_y=rim))
    fits=[]
    for key,placement in layout['objects'].items():
        extent=rows[key]['extents_xyz_m']
        for stage in ['initial','home','staging']:
            if stage not in placement:continue
            fixture_id=placement.get(stage+'_fixture',placement.get('home_fixture')if stage=='initial'else None)
            if fixture_id not in layout['fixtures']:continue
            fixture=layout['fixtures'][fixture_id];centre=fixture['pose']['position'];surface=rows[fixture['asset_id']]['support_surfaces'][0]
            point=placement[stage]['position'];assert abs(point[1]-fixture['support_top_world_y_m'])<1e-6
            margins=[]
            for i,axis in enumerate([0,2]):
                lo=point[axis]-extent[axis]/2;hi=point[axis]+extent[axis]/2
                lower=centre[axis]+surface['min_xz'][i];upper=centre[axis]+surface['max_xz'][i]
                margins.extend([lo-lower,upper-hi]);assert lo>=lower-1e-6 and hi<=upper+1e-6,(key,stage,axis,lo,hi,lower,upper)
            fits.append(dict(object=key,stage=stage,fixture=fixture_id,minimum_CPU_planar_margin_m=min(margins)))
    tests.append(dict(check='initial_home_staging_footprints_within_declared_flat_surfaces',passed=True,placements=len(fits)))
    collisions=[]
    for stage in ['initial','home','staging']:
        placements=[]
        for key,row in layout['objects'].items():
            if stage not in row:continue
            x,y,z=row[stage]['position'];ex,ey,ez=rows[key]['extents_xyz_m']
            placements.append((key,[(x-ex/2,x+ex/2),(y,y+ey),(z-ez/2,z+ez/2)]))
        for i,(a,ba)in enumerate(placements):
            for b,bb in placements[i+1:]:
                if all(overlap(ba[j],bb[j])for j in range(3)):collisions.append((stage,a,b))
    assert not collisions,collisions
    tests.append(dict(check='simultaneous_initial_home_and_staging_payload_AABB_nonoverlap',passed=True))
    fixtures=[]
    for key,row in layout['fixtures'].items():
        ext=rows[row['asset_id']]['extents_xyz_m'];x,y,z=row['pose']['position']
        fixtures.append((key,[(x-ext[0]/2,x+ext[0]/2),(y,y+ext[1]),(z-ext[2]/2,z+ext[2]/2)]))
    assert not[(a,b)for i,(a,aa)in enumerate(fixtures)for b,bb in fixtures[i+1:]if all(overlap(aa[j],bb[j])for j in range(3))]
    tests.append(dict(check='new_fixture_AABBs_nonoverlap_only_not_original_house_meshes',passed=True))
    approach=[]
    for key,row in layout['fixtures'].items():
        front=row['pose']['position'][0]+rows[row['asset_id']]['extents_xyz_m'][0]/2
        gap=row['front_approach_x']-front
        assert gap>=layout['actor_clearance_reference']['robot_capsule_radius_m']-1e-6,(key,gap)
        approach.append(dict(fixture=key,CPU_front_surface_gap_m=gap))
    tests.append(dict(check='front_stance_centres_clear_fixture_AABB_by_declared_robot_radius',passed=True,count=len(approach)))
    report=dict(status='CPU_STAGED_GEOMETRY_AND_DECLARED_LAYOUT_CONSISTENCY_PASS',independent=False,checks=tests,
        flat_surface_CPU_rays=surface_rays,declared_payload_fits=fits,front_approach_gaps=approach,
        not_checked=['Habitat collision representation or imports','Actual house furniture intersections','Navigable routes/fullbody/bar sweeps',
                     'Humanoid/robot FK or native grasp/release','Mesh origin to native body/COM calibration','Native basket opening or support ACK'],
        runtime_worlds=0,GPU=0,model_calls=0,
        asset_manifest_sha256=sha(ROOT/'assets/home_exercise_v2.json'),layout_sha256=sha(ROOT/'benchmark/scenarios/home_exercise_v2/layout_candidate.json'))
    out=ROOT/'assets/sources/home_exercise_v2/CPU_geometry_layout_checks.json'
    assert not out.exists(),'Preserve completed CPU check; use a new report name for later changes'
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],checks=len(tests),flat_rays=len(surface_rays),placements=len(fits),native=0)))


if __name__=='__main__':main()
