"""Dinner-v5 hand visibility and authored ladle stirring.

Native work helpers are imported lazily from the preserved v3 archive. These
motions do not advance the simulator, finish cooking or modify workflow state.
The runner owns native grasp/release, approach, clock and work acknowledgements.
The ladle is a kinematic, non-colliding presentation prop: the open pot's convex
collision approximation is not a fluid/contact model.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path

RIGHT_CHOP_LIFT_M = .08
LADLE_LENGTH_M = .28
BOWL_RADIUS_M = .037
BOWL_DEPTH_M = .026
BOWL_CENTER_LOCAL = (0., -LADLE_LENGTH_M, .014)
STIR_RADIUS_M = .032
STIR_PERIOD_SECONDS = 3.2


def _v3(value, name='vector'):
    result=tuple(float(x) for x in value)
    if len(result)!=3 or not all(math.isfinite(x) for x in result):
        raise ValueError(name+' must be a finite three-vector')
    return result


def _add(a,b):return tuple(x+y for x,y in zip(a,b))
def _sub(a,b):return tuple(x-y for x,y in zip(a,b))
def _mul(a,s):return tuple(x*s for x in a)
def _dot(a,b):return sum(x*y for x,y in zip(a,b))
def _norm(a):return math.sqrt(_dot(a,a))
def _cross(a,b):return(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def _unit(a):
    a=_v3(a);length=_norm(a)
    if length<1e-9:raise ValueError('Direction must be nonzero')
    return _mul(a,1/length)


def _matvec(matrix,vector):return tuple(_dot(row,vector)for row in matrix)


def raised_chop_targets(food_position,actor_right,*,right_lift=RIGHT_CHOP_LIFT_M):
    """Keep the archived left-hand target and lift only the knife hand."""
    food=_v3(food_position,'food position');right=_unit(actor_right)
    if not math.isfinite(right_lift)or not .03<=right_lift<=.18:
        raise ValueError('Additional knife-hand lift must be 0.03..0.18 metres')
    left=_add(food,(0.,.018,0.))
    knife_hand=_add(_add(food,_mul(right,.10)),(0.,.085+right_lift,0.))
    return left,knife_hand


def knife_rotation(direction):
    """Rows of a rotation: local +X blade aims down toward the ingredient."""
    x=_unit(direction);up=(0.,1.,0.)
    z=_cross(x,up)
    if _norm(z)<1e-6:z=_cross(x,(0.,0.,1.))
    z=_unit(z);y=_cross(z,x)
    return tuple(tuple(axis[row]for axis in(x,y,z))for row in range(3))


def alignment_rotation(source,target):
    """Proper rotation aligning two vectors, including the opposite case."""
    a,b=_unit(source),_unit(target);c=max(-1.,min(1.,_dot(a,b)))
    if c>1-1e-12:return((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
    if c<-1+1e-12:
        axis=_unit(_cross(a,(1.,0.,0.)if abs(a[0])<.8 else(0.,1.,0.)))
        return tuple(tuple(2*axis[i]*axis[j]-(1. if i==j else 0.)for j in range(3))for i in range(3))
    v=_cross(a,b);k=((0.,-v[2],v[1]),(v[2],0.,-v[0]),(-v[1],v[0],0.))
    k2=tuple(tuple(sum(k[i][m]*k[m][j]for m in range(3))for j in range(3))for i in range(3))
    return tuple(tuple((1. if i==j else 0.)+k[i][j]+k2[i][j]/(1+c)for j in range(3))for i in range(3))


def interpolate_joints(before,after,alpha,spherical_starts):
    """Shortest-hemisphere NLERP of native xyzw joints; other channels linear."""
    a,b=tuple(float(x)for x in before),tuple(float(x)for x in after)
    if len(a)!=len(b)or not a or not all(math.isfinite(x)for x in a+b)or not 0<=alpha<=1:
        raise ValueError('Matching finite joint arrays and alpha in 0..1 required')
    result=[x*(1-alpha)+y*alpha for x,y in zip(a,b)];used=set()
    for start in spherical_starts:
        if type(start)is not int or start<0 or start+4>len(a)or used.intersection(range(start,start+4)):
            raise ValueError('Distinct contained native quaternion slices required')
        used.update(range(start,start+4));qa=a[start:start+4];qb=b[start:start+4]
        if sum(x*y for x,y in zip(qa,qb))<0:qb=tuple(-x for x in qb)
        q=[x*(1-alpha)+y*alpha for x,y in zip(qa,qb)];length=math.sqrt(sum(x*x for x in q))
        if length<1e-9:raise ValueError('Native quaternion must have nonzero length')
        result[start:start+4]=[x/length for x in q]
    return result


def stir_bowl_local(phase,*,surface_y=.095,radius=STIR_RADIUS_M):
    if not all(math.isfinite(x)for x in(phase,surface_y,radius))or not .005<=radius<=.06:
        raise ValueError('Finite stirring phase/surface and 0.005..0.06m radius required')
    angle=2*math.pi*(phase%1.)
    return(radius*math.cos(angle),surface_y-.012,radius*math.sin(angle))


def stir_work_valid(hand_errors,*,grasped,bowl_inside,at_stove,hand_delta,delta_seconds):
    """Require measured FK motion, rather than accepting an advancing timer."""
    errors=tuple(float(x)for x in hand_errors)
    return bool(len(errors)==2 and all(math.isfinite(x)and 0<=x<.08 for x in errors)
        and grasped is True and bowl_inside is True and at_stove is True
        and math.isfinite(hand_delta)and hand_delta>1e-5
        and math.isfinite(delta_seconds)and 0<delta_seconds<=.5)


def _legacy():return importlib.import_module('partnr_bridge.dinner_visuals_v2')


def _native_transform(rotation,origin):
    import magnum as mn
    columns=[mn.Vector3([rotation[row][column]for row in range(3)])for column in range(3)]
    return mn.Matrix4.from_(mn.Matrix3(*columns),mn.Vector3(origin))


@dataclass
class RaisedChopPose:
    work: object=field(repr=False)
    requested_lift: float=RIGHT_CHOP_LIFT_M

    def apply(self):
        self.work.apply();legacy=_legacy();hands=legacy._measure_hands(self.work.pose.human)
        direction=_sub(self.work.knife_target_food,hands[1])
        self.work.knife.transformation=_native_transform(knife_rotation(direction),hands[1])
        return self

    def restore(self):self.work.restore()

    def audit(self):
        result=self.work.audit();hands=result['actual_hand_world']
        result.update(mode='left_food_raised_right_knife_v5',right_hand_additional_lift_m=self.requested_lift,
            actual_right_above_left_m=hands[1][1]-hands[0][1],
            hands_visually_separated=hands[1][1]-hands[0][1]>.08,
            knife_direction_world=list(_unit(_sub(self.work.knife_target_food,hands[1]))),
            original_archive_modified=False)
        return result


def set_raised_chop_pose(env,targetobj,station,knife=None,*,human_uid=1,food_position=None,
                         right_lift=RIGHT_CHOP_LIFT_M,face_target=True,correction_rounds=4):
    legacy=_legacy();food=legacy._object(env,targetobj)
    if isinstance(station,legacy.CuttingStation):
        knife=station.knife if knife is None else knife
        if food_position is None:
            food_position=_add(station.top_world,(-.025,-float(food.collision_shape_aabb.min[1])+.003,0.))
    if knife is None or food_position is None:raise ValueError('Native knife and an explicit ingredient position required')
    food_position=_v3(food_position);human=legacy._human(legacy._sim(env),human_uid)
    provisional=legacy.set_human_work_pose(env,food_position,human_uid=human_uid,
        face_target=face_target,allow_manual_fallback=False)
    right=legacy._right_axis(human);provisional.restore()
    targets=raised_chop_targets(food_position,right,right_lift=right_lift)
    center=_mul(_add(*targets),.5)
    pose=legacy._merge_pose(env,center,targets,human_uid=human_uid,
        face_target=face_target,correction_rounds=correction_rounds)
    work=legacy.TwoHandWorkPose(pose,food,[list(v)for v in targets],'left_food_raised_right_knife_v5',
        food_fixed_position=list(food_position),knife=legacy._object(env,knife),knife_target_food=list(food_position))
    return RaisedChopPose(work,right_lift).apply()


def _bowl_vertices(*,segments=24,rings=8):
    center=BOWL_CENTER_LOCAL
    return tuple(_add(center,(BOWL_RADIUS_M*math.sin(math.pi*i/(2*rings))*math.cos(2*math.pi*j/segments),
        -BOWL_DEPTH_M*math.cos(math.pi*i/(2*rings)),
        BOWL_RADIUS_M*math.sin(math.pi*i/(2*rings))*math.sin(2*math.pi*j/segments)))
        for i in range(rings+1)for j in range(segments))


def write_ladle_mesh(path):
    """Write an original steel ladle mesh with an open, thin-walled bowl."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    vertices=[];faces=[]
    def vertex(point):vertices.append(tuple(point));return len(vertices)
    def tube(start,end,radius,material,segments=16):
        direction=_unit(_sub(end,start));reference=(1.,0.,0.)if abs(direction[0])<.8 else(0.,0.,1.)
        u=_unit(_cross(direction,reference));v=_cross(direction,u)
        rings=[]
        for center in(start,end):
            rings.append([vertex(_add(center,_mul(_add(_mul(u,math.cos(2*math.pi*j/segments)),
                _mul(v,math.sin(2*math.pi*j/segments))),radius)))for j in range(segments)])
        for j in range(segments):
            k=(j+1)%segments;faces.append((material,(rings[0][j],rings[0][k],rings[1][k],rings[1][j])))
        faces.append((material,tuple(reversed(rings[0]))));faces.append((material,tuple(rings[1])))
    tube((0.,.035,0.),(0.,-.245,0.),.0058,'steel')
    tube((0.,-.245,0.),(0.,-LADLE_LENGTH_M+.002,-.021),.0058,'steel')
    tube((0.,.033,0.),(0.,-.043,0.),.009,'grip')
    segments,rings=24,8;shells=[]
    for inner in(False,True):
        radius=BOWL_RADIUS_M-(.0025 if inner else 0.);depth=BOWL_DEPTH_M-(.0025 if inner else 0.)
        grid=[]
        for i in range(rings+1):
            theta=math.pi*i/(2*rings)
            grid.append([vertex(_add(BOWL_CENTER_LOCAL,(radius*math.sin(theta)*math.cos(2*math.pi*j/segments),
                -depth*math.cos(theta),radius*math.sin(theta)*math.sin(2*math.pi*j/segments))))for j in range(segments)])
        for i in range(rings):
            for j in range(segments):
                k=(j+1)%segments;face=(grid[i][j],grid[i+1][j],grid[i+1][k],grid[i][k])
                faces.append(('steel',tuple(reversed(face))if inner else face))
        shells.append(grid[-1])
    for j in range(segments):
        k=(j+1)%segments;faces.append(('steel',(shells[0][j],shells[1][j],shells[1][k],shells[0][k])))
    material=path.with_suffix('.mtl');material.write_text(
        'newmtl steel\nKa .22 .24 .26\nKd .64 .68 .72\nKs .70 .70 .70\nNs 72\n'
        'newmtl grip\nKa .025 .03 .035\nKd .065 .075 .085\nKs .08 .08 .08\nNs 16\n',encoding='utf-8')
    lines=['mtllib '+material.name]+['v %.7f %.7f %.7f'%p for p in vertices];previous=None
    for name,face in faces:
        if name!=previous:lines.append('usemtl '+name);previous=name
        lines.append('f '+' '.join(str(i)for i in face))
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path.with_suffix('.geometry.json').write_text(json.dumps(dict(schema='procedural_dinner_ladle_v1',
        grip_origin=[0,0,0],bowl_center=list(BOWL_CENTER_LOCAL),bowl_radius=BOWL_RADIUS_M,
        bowl_depth=BOWL_DEPTH_M,original_project_geometry=True,open_bowl=True,
        collidable=False,contact_or_fluid_simulation=False),indent=2)+'\n',encoding='utf-8')
    return path.resolve()


def create_ladle(env,asset_dir,*,position=None,name='dinner_v5_ladle'):
    """Return a native rigid prop. Position denotes the canonical grip origin."""
    import magnum as mn
    mesh=write_ladle_mesh(Path(asset_dir)/'soup_ladle.obj')
    obj=_legacy()._rigid_prop(env,mesh,name,collidable=False)
    obj.translation=mn.Vector3(_v3(position if position is not None else(0.,-1000.,0.)))
    return obj


@dataclass
class LadleStirPose:
    env: object=field(repr=False)
    pose: object=field(repr=False)
    pot: object=field(repr=False)
    ladle: object=field(repr=False)
    keyframes: tuple=field(repr=False)
    spherical_starts: tuple
    left_target: tuple
    actor_right: tuple
    start_time: float
    period: float=STIR_PERIOD_SECONDS
    surface_y: float=.095
    pot_radius: float=.15
    pot_height: float=.24
    grasp_manager: object=field(default=None,repr=False)
    _last_time: float|None=field(default=None,init=False,repr=False)
    _last_hand: tuple|None=field(default=None,init=False,repr=False)
    _sample: dict=field(default_factory=dict,init=False,repr=False)

    def apply(self,native_time_seconds=None):
        import magnum as mn
        legacy=_legacy();now=float(legacy._sim(self.env).get_world_time()if native_time_seconds is None else native_time_seconds)
        if not math.isfinite(now)or now<self.start_time-1e-7 or self._last_time is not None and now<self._last_time-1e-7:
            raise RuntimeError('Stir motion requires the actual monotone native clock')
        phase=((now-self.start_time)/self.period)%1.;position=phase*len(self.keyframes)
        index=int(position)%len(self.keyframes);alpha=position-math.floor(position)
        self.pose.joints=interpolate_joints(self.keyframes[index],self.keyframes[(index+1)%len(self.keyframes)],alpha,self.spherical_starts)
        self.pose.apply();hands=tuple(_v3(p)for p in legacy._measure_hands(self.pose.human))
        local_target=stir_bowl_local(phase,surface_y=self.surface_y)
        target=_v3(self.pot.transformation.transform_point(mn.Vector3(local_target)))
        rotation=alignment_rotation(BOWL_CENTER_LOCAL,_sub(target,hands[1]))
        self.ladle.transformation=_native_transform(rotation,hands[1])
        actual_bowl=_add(hands[1],_matvec(rotation,BOWL_CENTER_LOCAL))
        inverse=self.pot.transformation.inverted()
        local_points=[_v3(inverse.transform_point(mn.Vector3(_add(hands[1],_matvec(rotation,p)))))for p in _bowl_vertices()]
        radial=max(math.hypot(p[0],p[2])for p in local_points)
        low,high=min(p[1]for p in local_points),max(p[1]for p in local_points)
        inside=radial<=self.pot_radius-.015 and low>=-self.pot_height/2+.014 and high<=self.pot_height/2+.002
        right_target=_add(target,_hand_offset(self.actor_right))
        errors=[_norm(_sub(hands[0],self.left_target)),_norm(_sub(hands[1],right_target))]
        gm=self.grasp_manager if self.grasp_manager is not None else legacy._sim(self.env).agents_mgr[self.pose.uid].grasp_mgr
        grasped=bool(gm.is_grasped and gm.snap_idx==self.ladle.object_id)
        at_stove=math.hypot(*(_sub(_v3(self.pose.human.base_pos),_v3(self.pot.translation))[i]for i in(0,2)))<1.2
        dt=0. if self._last_time is None else now-self._last_time
        delta=0. if self._last_hand is None else _norm(_sub(hands[1],self._last_hand))
        # Reapplying a pose during the same instant must not erase its measured
        # preceding interval, e.g. when the recorder captures another view.
        if self._last_time is not None and abs(dt)<1e-7:
            delta=self._sample.get('right_hand_delta_m',0.);dt=self._sample.get('motion_sample_dt_seconds',0.)
        else:self._last_time,self._last_hand=now,hands[1]
        valid=stir_work_valid(errors,grasped=grasped,bowl_inside=inside,at_stove=at_stove,hand_delta=delta,delta_seconds=dt)
        self._sample=dict(mode='right_hand_ladle_stir_v5',human_uid=self.pose.uid,visual_only=True,static_pose=False,
            physical_contact_simulated=False,fluid_simulated=False,native_time_seconds=now,
            motion_phase=phase,period_seconds=self.period,keyframe_count=len(self.keyframes),
            actual_hand_world=[list(p)for p in hands],target_hand_world=[list(self.left_target),list(right_target)],
            hand_target_distances_m=errors,right_hand_grip_distance_m=_norm(_sub(_v3(self.ladle.translation),hands[1])),
            right_hand_delta_m=delta,motion_sample_dt_seconds=dt,ladle_handle=self.ladle.handle,
            ladle_native_id=int(self.ladle.object_id),ladle_grasped=grasped,bowl_inside_pot=bool(inside),
            bowl_world=list(actual_bowl),bowl_target_world=list(target),bowl_radial_extent_m=radial,
            bowl_local_height_range_m=[low,high],human_at_stove=bool(at_stove),stir_motion_valid=valid,
            original_archive_modified=False)
        return self

    def restore(self):
        """Restore human only. Caller desnap/releases and parks the ladle."""
        self.pose.restore()

    def audit(self):
        """Read actual FK/object/grasp state without advancing or changing pose."""
        import magnum as mn
        legacy=_legacy();result=deepcopy(self._sample)
        if not result:return result
        sim=legacy._sim(self.env);hands=tuple(_v3(v)for v in legacy._measure_hands(self.pose.human))
        gm=self.grasp_manager if self.grasp_manager is not None else sim.agents_mgr[self.pose.uid].grasp_mgr
        grasped=bool(gm.is_grasped and gm.snap_idx==self.ladle.object_id)
        grip_distance=_norm(_sub(_v3(self.ladle.translation),hands[1]))
        inverse=self.pot.transformation.inverted()
        points=[_v3(inverse.transform_point(self.ladle.transformation.transform_point(mn.Vector3(v))))for v in _bowl_vertices()]
        radial=max(math.hypot(v[0],v[2])for v in points)
        low,high=min(v[1]for v in points),max(v[1]for v in points)
        inside=radial<=self.pot_radius-.015 and low>=-self.pot_height/2+.014 and high<=self.pot_height/2+.002
        errors=[_norm(_sub(hands[i],result['target_hand_world'][i]))for i in(0,1)]
        at_stove=math.hypot(*(_sub(_v3(self.pose.human.base_pos),_v3(self.pot.translation))[i]for i in(0,2)))<1.2
        current_time=float(sim.get_world_time());fresh=abs(current_time-result['native_time_seconds'])<.01
        result.update(actual_hand_world=[list(v)for v in hands],hand_target_distances_m=errors,
            right_hand_grip_distance_m=grip_distance,ladle_grasped=grasped,bowl_inside_pot=bool(inside),
            bowl_world=list(_v3(self.ladle.transformation.transform_point(mn.Vector3(BOWL_CENTER_LOCAL)))),
            bowl_radial_extent_m=radial,bowl_local_height_range_m=[low,high],human_at_stove=bool(at_stove),
            native_clock_matches_sample=fresh,
            stir_motion_valid=fresh and grip_distance<.025 and stir_work_valid(errors,
                grasped=grasped,bowl_inside=inside,at_stove=at_stove,
                hand_delta=result['right_hand_delta_m'],delta_seconds=result['motion_sample_dt_seconds']))
        return result


def _hand_offset(actor_right):
    outward=.09;length=_norm(BOWL_CENTER_LOCAL)
    return _add(_mul(actor_right,outward),(0.,math.sqrt(length*length-outward*outward),0.))


def set_ladle_stir_pose(env,pot,ladle,native_time_seconds,*,human_uid=1,keyframes=4,
                       period_seconds=STIR_PERIOD_SECONDS,soup_surface_y=.095,pot_radius=.15,pot_height=.24,
                       grasp_manager=None):
    """Precompute native FK/IK arms once; caller snaps ladle after construction.

    Call while the human's native grasp manager is empty. Every keyframe uses
    one fixed reach center/root; no per-frame IK, human navigation or clock step
    occurs. The runner must desnap before restore() and assign a supported rest.
    """
    import magnum as mn
    import numpy as np
    legacy=_legacy();pot=legacy._object(env,pot);ladle=legacy._object(env,ladle)
    if keyframes not in(4,8)or not math.isfinite(period_seconds)or period_seconds<1.5:
        raise ValueError('Four/eight keyframes and a finite period >=1.5 seconds required')
    now=float(native_time_seconds)
    if not math.isfinite(now)or now<0:raise ValueError('Actual nonnegative native time required')
    sim=legacy._sim(env);human=legacy._human(sim,human_uid)
    manager=grasp_manager if grasp_manager is not None else sim.agents_mgr[human_uid].grasp_mgr
    if manager.is_grasped:
        raise RuntimeError('Ladle IK must be prepared before installing the native ladle grasp')
    origin=_v3(pot.translation)
    provisional=legacy.set_human_work_pose(env,_add(origin,(0.,soup_surface_y+.12,0.)),human_uid=human_uid,
        face_target=True,allow_manual_fallback=False)
    right=_v3(legacy._right_axis(human));provisional.restore()
    left=_add(_add(origin,_mul(right,-pot_radius)),(0.,soup_surface_y+.035,0.))
    nominal_bowl=_v3(pot.transformation.transform_point(mn.Vector3(0.,soup_surface_y-.012,0.)))
    center=_mul(_add(left,_add(nominal_bowl,_hand_offset(right))),.5)
    first=None;frames=[]
    try:
        for index in range(keyframes):
            bowl=_v3(pot.transformation.transform_point(mn.Vector3(stir_bowl_local(index/keyframes,surface_y=soup_surface_y))))
            target=_add(bowl,_hand_offset(right))
            sample=legacy._merge_pose(env,center,[left,target],human_uid=human_uid,face_target=True,correction_rounds=4)
            try:
                if first is None:first=sample
                elif(not np.allclose(np.asarray(sample.base),np.asarray(first.base),atol=1e-5,rtol=0)
                        or not np.allclose(np.asarray(sample.offset),np.asarray(first.offset),atol=1e-5,rtol=0)):
                    raise RuntimeError('Stir keyframes changed the shared native root/offset')
                frames.append(tuple(float(v)for v in sample.joints))
            finally:sample.restore()
        starts=tuple(int(human.sim_obj.get_link_joint_pos_offset(link))for link in human.sim_obj.get_link_ids()
            if int(human.sim_obj.get_link_num_joint_pos(link))==4)
        pose=LadleStirPose(env,first,pot,ladle,tuple(frames),starts,left,right,now,
            period_seconds,soup_surface_y,pot_radius,pot_height,grasp_manager=grasp_manager)
        return pose.apply(now)
    except BaseException:
        if first is not None:first.restore()
        raise
