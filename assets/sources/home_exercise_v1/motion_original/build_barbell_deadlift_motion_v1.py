"""Author a barbell variant while preserving the previous deadlift body path.

This is a CPU kinematic resource, not mocap, a Habitat run, or dynamics.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT if (PROJECT/'objects/barbell/mesh.glb').exists() else PROJECT / 'artifacts/home_workout_barbell_deadlift_v1'
OUT = BASE / 'authored_motion'
FPS, PREVIEW_FPS = 30, 10
FEMUR = SHIN = .43
UPPER_ARM = FOREARM = .33
TORSO = .48
GRIP_X, GRIP_Y, GRIP_Z = .075, .225, .30
BOTTOM_HIP_X, BOTTOM_HIP_Y, STANDING_HIP_Y = -.22, .72, .92
BOTTOM_HINGE = math.radians(75)
NAMES = ['pelvis','spine','chest','neck','head',
         'left_hip','left_knee','left_ankle','left_heel','left_toe',
         'right_hip','right_knee','right_ankle','right_heel','right_toe',
         'left_shoulder','left_elbow','left_hand',
         'right_shoulder','right_elbow','right_hand']
PARENT = {'spine':'pelvis','chest':'spine','neck':'chest','head':'neck',
          'left_hip':'pelvis','left_knee':'left_hip','left_ankle':'left_knee',
          'left_heel':'left_ankle','left_toe':'left_heel',
          'right_hip':'pelvis','right_knee':'right_hip','right_ankle':'right_knee',
          'right_heel':'right_ankle','right_toe':'right_heel',
          'left_shoulder':'chest','left_elbow':'left_shoulder','left_hand':'left_elbow',
          'right_shoulder':'chest','right_elbow':'right_shoulder','right_hand':'right_elbow'}
INDEX = {name:i for i,name in enumerate(NAMES)}
SEGMENTS = [('standing',.6,1,1,0),('bend_to_bar',1.6,1,0,0),('grip',.6,0,0,0)]
for rep in range(1,4):
    SEGMENTS += [('lift',1.5,0,1,rep),('standing_hold',.4,1,1,rep),
                 ('lower',1.5,1,0,rep),('floor_hold',.4,0,0,rep)]
SEGMENTS += [('release',.5,0,0,0),('stand_after_release',1.6,0,1,0),('finished',.5,1,1,0)]


def smooth(t):
    t = float(np.clip(t,0,1))
    return t*t*(3-2*t)


def two_bone(a,c,l1,l2,pole):
    delta=c-a;distance=float(np.linalg.norm(delta))
    if not abs(l1-l2)+1e-9 < distance < l1+l2-1e-9:
        raise ValueError(f'Unreachable IK target {distance}')
    direction=delta/distance
    bend=np.asarray(pole,dtype=float)-direction*float(np.dot(pole,direction))
    if np.linalg.norm(bend)<1e-8:raise ValueError('Degenerate IK pole')
    bend/=np.linalg.norm(bend)
    along=(l1*l1-l2*l2+distance*distance)/(2*distance)
    return a+direction*along+bend*math.sqrt(max(l1*l1-along*along,0))


def phase_at(t):
    start=0.
    for name,duration,a,b,rep in SEGMENTS:
        if t < start+duration-1e-9 or name=='finished':
            p=float(np.clip((t-start)/duration,0,1))
            return name,a+(b-a)*smooth(p),p,rep
        start+=duration
    raise AssertionError('Uncovered time')


def body(u):
    pelvis=np.array([BOTTOM_HIP_X*(1-u),BOTTOM_HIP_Y+(STANDING_HIP_Y-BOTTOM_HIP_Y)*u,0.])
    hinge=BOTTOM_HINGE*(1-u)
    axis=np.array([math.sin(hinge),math.cos(hinge),0.])
    return pelvis,axis,pelvis+TORSO*axis,hinge


_,_,BOTTOM_SHOULDERS,_=body(0)
ARM_REACH=float(np.linalg.norm(BOTTOM_SHOULDERS+np.array([0,0,.17])-np.array([GRIP_X,GRIP_Y,GRIP_Z])))
assert ARM_REACH < UPPER_ARM+FOREARM


def pose_at(t):
    phase,u,p,rep=phase_at(t)
    pelvis,axis,shoulder_center,hinge=body(u)
    if phase=='standing':hand_z=.22
    elif phase=='bend_to_bar':hand_z=.22+(GRIP_Z-.22)*smooth(p)
    elif phase=='release':hand_z=GRIP_Z if p<=.5 else GRIP_Z+(.26-GRIP_Z)*smooth((p-.5)*2)
    elif phase=='stand_after_release':hand_z=.26+(.22-.26)*smooth(p)
    elif phase=='finished':hand_z=.22
    else:hand_z=GRIP_Z
    horizontal=shoulder_center[0]-GRIP_X
    lateral=.17-hand_z
    vertical_square=ARM_REACH*ARM_REACH-horizontal*horizontal-lateral*lateral
    if vertical_square<=0:raise ValueError('Unreachable grip height')
    hand_y=shoulder_center[1]-math.sqrt(vertical_square)
    joints={'pelvis':pelvis,'spine':pelvis+axis*TORSO*.5,'chest':shoulder_center,
            'neck':shoulder_center+axis*.065,'head':shoulder_center+axis*.16}
    for side,sign in (('left',-1),('right',1)):
        hip=pelvis+np.array([0,0,sign*.12]);ankle=np.array([0.,.075,sign*.14])
        knee=two_bone(hip,ankle,FEMUR,SHIN,np.array([1.,0,0]))
        shoulder=shoulder_center+np.array([0,0,sign*.17])
        hand=np.array([GRIP_X,hand_y,sign*hand_z])
        elbow=two_bone(shoulder,hand,UPPER_ARM,FOREARM,np.array([-.4,0,sign]))
        joints.update({side+'_hip':hip,side+'_knee':knee,side+'_ankle':ankle,
                       side+'_heel':np.array([-.06,.025,sign*.14]),
                       side+'_toe':np.array([.17,.025,sign*.14]),
                       side+'_shoulder':shoulder,side+'_elbow':elbow,side+'_hand':hand})
    held=(phase in ('lift','standing_hold','lower','floor_hold') or
          (phase=='grip' and p>=.5) or (phase=='release' and p<.5))
    base_y=hand_y-GRIP_Y if held else 0.
    if base_y < -1e-8:raise ValueError('Barbell below ground')
    transform=np.eye(4);transform[:3,3]=[GRIP_X,max(0.,base_y),0.]
    targets=np.array([[GRIP_X,max(0.,base_y)+GRIP_Y,-GRIP_Z],
                      [GRIP_X,max(0.,base_y)+GRIP_Y,GRIP_Z]])
    return dict(positions=np.array([joints[n] for n in NAMES]),phase=phase,rep=rep,
                held=held,transform=transform,grip_targets=targets,hinge=hinge,u=u)


def checks(positions,records):
    lengths=[]
    for side in ('left','right'):
        for a,b,length in ((side+'_hip',side+'_knee',FEMUR),(side+'_knee',side+'_ankle',SHIN),
                           (side+'_shoulder',side+'_elbow',UPPER_ARM),(side+'_elbow',side+'_hand',FOREARM)):
            lengths.append(float(np.max(np.abs(np.linalg.norm(positions[:,INDEX[a]]-positions[:,INDEX[b]],axis=1)-length))))
    feet=[s+'_'+p for s in ('left','right') for p in ('ankle','heel','toe')]
    drift=max(float(np.max(np.linalg.norm(positions[:,INDEX[n]]-positions[0,INDEX[n]],axis=1))) for n in feet)
    held=np.array([r['held'] for r in records])
    targets=np.array([r['grip_targets'] for r in records])
    hand_error=float(np.max(np.linalg.norm(positions[:,[INDEX['left_hand'],INDEX['right_hand']]][held]-targets[held],axis=2)))
    previous=PROJECT/'artifacts/home_workout_deadlift_v1/authored_motion/authored_deadlift_positions.npz'
    previous_error=None
    previous_hash=None
    if previous.exists():
        old=np.load(previous,allow_pickle=False)
        keep=[i for i,n in enumerate(NAMES) if not n.endswith(('_elbow','_hand'))]
        assert positions.shape==old['positions_m'].shape
        previous_error=float(np.max(np.abs(positions[:,keep]-old['positions_m'][:,keep])))
        previous_hash=hashlib.sha256(previous.read_bytes()).hexdigest()
        assert previous_error < 1e-10
    bases=np.array([r['transform'][1,3] for r in records])
    assert np.isfinite(positions).all() and max(lengths)<1e-8 and drift<1e-10 and hand_error<1e-8
    assert bases.min()>=-1e-10
    return dict(all_positions_finite=True,all_IK_targets_reachable=True,
                max_link_length_error_m=max(lengths),fixed_foot_drift_m=drift,
                held_hand_to_authored_bar_grip_error_m=hand_error,
                bar_base_y_range_m=[float(bases.min()),float(bases.max())],
                prior_non_arm_joint_max_difference_m=previous_error,prior_position_resource_sha256=previous_hash,
                body_mesh_collision_or_anatomy_validated=False,native_handle_alignment_validated=False)


def load_triangles():
    sys.path.insert(0,str(PROJECT/'.asset_cpu_runtime'))
    import trimesh
    scene=trimesh.load(BASE/'objects/barbell/mesh.glb',force='scene',process=False)
    triangles=[]
    for node in scene.graph.nodes_geometry:
        transform,name=scene.graph[node];mesh=scene.geometry[name]
        vertices=trimesh.transform_points(mesh.vertices,transform)
        normal=np.array([.4,.8,.35]);normal/=np.linalg.norm(normal)
        material=getattr(mesh.visual,'material',None)
        rgba=getattr(material,'baseColorFactor',None)
        if rgba is None:rgba=np.array([110,120,130,255])
        colors=np.repeat(np.asarray(rgba)[None,:],len(mesh.faces),axis=0)
        for face,color in zip(mesh.faces,colors):
            tri=vertices[face]
            n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);n/=max(np.linalg.norm(n),1e-12)
            light=.53+.47*abs(float(n@normal))
            rgb=tuple(int(np.clip(c*light,0,255)) for c in color[:3])
            triangles.append((tri,rgb))
    assert triangles
    return triangles


def preview(path,positions,records,times):
    ffmpeg=PROJECT/'artifacts/dinner_prep_v1/media/ffmpeg-win-x86_64-v7.1.exe'
    command=[str(ffmpeg),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
             '-s','1280x760','-framerate',str(PREVIEW_FPS),'-i','-','-an','-c:v','libx264',
             '-crf','20','-preset','fast','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(path)]
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/arial.ttf',n)
    mesh=load_triangles()
    process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    samples=list(range(0,len(times),FPS//PREVIEW_FPS))
    # Orthographic projection of the actual supplied mesh, not a bell icon.
    ordered={h:sorted(mesh,key=lambda item:float(item[0][:,d].mean())) for h,d in ((2,0),(0,2))}
    try:
        for frame in samples:
            r=records[frame];joint=positions[frame]
            image=Image.new('RGB',(1280,760),'#f4f6f8');draw=ImageDraw.Draw(image)
            draw.text((22,14),'BARBELL DEADLIFT | AUTHORED KINEMATIC REFERENCE',font=font(26),fill='#18293a')
            draw.text((22,51),'3 repetitions | same torso / leg motion | 0.60 m two-hand grip | actual supplied barbell mesh',font=font(20),fill='#465769')
            draw.text((22,87),f'{times[frame]:.2f}s | {r["phase"]} | rep {r["rep"] or "-"} | held: {r["held"]}',font=font(21),fill='#263c50')
            for pane,horizontal,label in ((0,2,'FRONT'),(1,0,'SIDE')):
                center=320+pane*640;scale=250
                def project(point):return center+float(point[horizontal])*scale,650-float(point[1])*scale
                draw.text((pane*640+25,135),label,font=font(20),fill='#465769')
                draw.line((pane*640+20,650,pane*640+620,650),fill='#a8b5bf',width=2)
                translation=r['transform'][:3,3]
                for triangle,color in ordered[horizontal]:
                    draw.polygon([project(v+translation) for v in triangle],fill=color)
                for child,parent in PARENT.items():
                    draw.line((*project(joint[INDEX[parent]]),*project(joint[INDEX[child]])),fill='#1979a7',width=5)
                for point in joint:
                    x,y=project(point);draw.ellipse((x-4,y-4,x+4,y+4),fill='#213b4d')
                x,y=project(joint[INDEX['head']]);draw.ellipse((x-18,y-21,x+18,y+21),outline='#213b4d',width=3)
                for target in r['grip_targets']:
                    x,y=project(target);draw.ellipse((x-5,y-5,x+5,y+5),fill='#e99430' if r['held'] else '#a99b73')
            draw.text((22,691),'New procedural barbell + author-defined skeleton. No mocap, Habitat execution, or force/contact simulation.',font=font(19),fill='#536572')
            draw.text((22,722),'Reference motion only: native humanoid fitting, foot/contact checks and task-controller integration remain.',font=font(18),fill='#536572')
            if frame==75:image.save(OUT/'barbell_lowered.png')
            if frame==132:image.save(OUT/'barbell_raised.png')
            process.stdin.write(image.tobytes())
        process.stdin.close();error=process.stderr.read().decode(errors='replace')
        if process.wait(timeout=60):raise RuntimeError(error)
    except BaseException:process.kill();raise
    return len(samples)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    duration=sum(s[1] for s in SEGMENTS);times=np.arange(round(duration*FPS)+1)/FPS
    records=[pose_at(float(t)) for t in times]
    positions=np.array([r['positions'] for r in records]);report=checks(positions,records)
    resource=OUT/'barbell_deadlift_positions.npz'
    np.savez_compressed(resource,positions_m=positions,timestamps_seconds=times,joint_names=np.array(NAMES),
        parent_indices=np.array([INDEX.get(PARENT.get(n),-1) for n in NAMES]),
        barbell_transform_world=np.array([r['transform'] for r in records]),
        authored_bar_grip_targets_world_m=np.array([r['grip_targets'] for r in records]),
        held=np.array([r['held'] for r in records]),phase=np.array([r['phase'] for r in records]),
        repetition=np.array([r['rep'] for r in records]),hinge_radians=np.array([r['hinge'] for r in records]))
    video=OUT/'barbell_deadlift_preview.mp4';frames=preview(video,positions,records,times)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(schema='authored_barbell_deadlift_reference_v1',authored_kinematic=True,captured_mocap=False,
        native_exercise_executed=False,retargeting_complete=False,new_GPU_runs=0,
        repetition_count=3,duration_seconds=duration,fps=FPS,frame_count=len(times),
        units='metres, seconds, radians',axes=dict(up='+Y',forward='+X',shaft='+/-Z'),
        body_path='Pelvis, torso, hips, knees, ankles, feet, shoulders and timeline preserved from kettlebell reference; elbows/hands refitted.',
        grip=dict(x_world_m=GRIP_X,height_above_asset_base_m=GRIP_Y,z_local_m=[-GRIP_Z,GRIP_Z],
                  separation_m=2*GRIP_Z,mesh_local_points_m=[[0,GRIP_Y,-GRIP_Z],[0,GRIP_Y,GRIP_Z]],
                  native_alignment_verified=False),checks=report,
        segments=[dict(phase=n,duration_seconds=d,body_fraction_start=a,body_fraction_end=b,rep=r) for n,d,a,b,r in SEGMENTS],
        resources=dict(positions=dict(path=resource.name,sha256=sha(resource)),
                       preview=dict(path=video.name,sha256=sha(video),fps=PREVIEW_FPS,frames=frames)),
        generator=dict(path='../../../tools/build_barbell_deadlift_motion_v1.py',sha256=sha(Path(__file__))),
        limitations=['Authored motion, not biomechanical validation or captured mocap.',
                     'Mesh and positional IK do not establish physical grip, balance, force, load or real robot carrying.',
                     'Habitat humanoid integration remains.'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(preview=str(video),preview_frames=frames,checks=report),indent=2))


if __name__=='__main__':main()
