"""Task-owned standing two-hand native FK adapter.

Adapted from preserved dinner_visuals_v2.py SHA
ff923504cdc2f96baa3d8954cae516116a32512456f3159d1c66443588dcdbbf.
No kitchen props or native imports at module import time.
"""
import importlib.util
import math
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def _reach_module():
    path = Path(__file__).resolve().parents[2] / 'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
    spec = importlib.util.spec_from_file_location('workspace_archived_reach', path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def _sim(env):
    return getattr(env, 'sim', env)

def set_human_work_pose(*args, **kwargs):
    return _reach_module().set_human_work_pose(*args, **kwargs)

def controller(env, uid):
    return _reach_module()._controller(env, uid)

def _arm_slices(human, urdf_path=None):
    """Use native parentage, excluding joints shared by the two EE chains."""
    obj = human.sim_obj
    ee_links = list(human.params.ee_links)
    if len(ee_links) < 2:
        raise RuntimeError("Native humanoid needs two end-effector links")

    parent = getattr(obj, "get_link_parent", None)
    parent_source = "native_link_parent_API"
    if parent is None and urdf_path is not None:
        import xml.etree.ElementTree as ET

        document = ET.parse(str(urdf_path)).getroot()
        parents = {joint.find("child").attrib["link"]: joint.find("parent").attrib["link"]
                   for joint in document.findall("joint")
                   if joint.find("child") is not None and joint.find("parent") is not None}
        native_names = {obj.get_link_name(link): link for link in obj.get_link_ids()}
        parent_ids = {link: native_names.get(parents.get(name), -1)
                      for name, link in native_names.items()}
        parent = lambda link: parent_ids[link]
        parent_source = "native_link_names_plus_actual_URDF_parentage"

    def chain(link):
        result, seen = [], set()
        while link >= 0:
            if link in seen:
                raise RuntimeError("Cycle in humanoid link parent chain")
            seen.add(link)
            result.append(link)
            if parent is None:
                raise AttributeError("No native/URDF parentage available")
            link = parent(link)
        return result

    try:
        paths = [chain(int(link)) for link in ee_links[:2]]
        shared = set(paths[0]) & set(paths[1])
        side_links = [[link for link in path if link not in shared] for path in paths]
        method = "exclusive_native_EE_ancestor_chains"
    except AttributeError:
        # Older bindings may lack get_link_parent. Names are audited explicitly.
        side_links = [[], []]
        for link in obj.get_link_ids():
            name = obj.get_link_name(link).lower()
            if not any(part in name for part in ("collar", "shoulder", "elbow", "wrist", "hand")):
                continue
            if "left" in name or name.startswith("l_"):
                side_links[0].append(link)
            elif "right" in name or name.startswith("r_"):
                side_links[1].append(link)
        method = "named_arm_joint_fallback"
    slices, names, joint_slices = [], [], []
    for links in side_links:
        group, group_names, joints = [], [], []
        for link in links:
            count = int(obj.get_link_num_joint_pos(link))
            if count:
                start = int(obj.get_link_joint_pos_offset(link))
                group.extend(range(start, start + count))
                group_names.append(obj.get_link_name(link))
                joints.append(dict(start=start, count=count,
                                   name=obj.get_link_name(link)))
        if not group:
            raise RuntimeError("Could not resolve both native arm joint chains")
        slices.append(group)
        names.append(group_names)
        joint_slices.append(joints)
    return slices, dict(method=method, parent_source=parent_source, arm_links=names,
                        position_indices=[list(x) for x in slices],
                        joint_slices=joint_slices)


def _measure_hands(human):
    import numpy as np
    return [np.asarray(human.ee_transform(hand).translation, dtype=float)
            for hand in (0, 1)]


def _quaternion_increment(quaternion, axis, angle):
    """Postmultiply a native xyzw quaternion by a local-axis increment."""
    import numpy as np

    q = np.asarray(quaternion, dtype=float)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    vector = np.zeros(3)
    vector[axis] = math.sin(angle*.5)
    scalar = math.cos(angle*.5)
    result = np.concatenate((q[3]*vector + scalar*q[:3] + np.cross(q[:3], vector),
                             [q[3]*scalar - float(np.dot(q[:3], vector))]))
    return result / max(float(np.linalg.norm(result)), 1e-12)


def _refine_native_hands(static, targets, chain_info, *, iterations=48,
                          epsilon=.008, tolerance=.009):
    """Damped positional IK through actual native FK, with the root frozen.

    No simulator ticks, physics or rewards are evaluated. Numerical Jacobians
    use native joint-position offsets and actual ee_transform outputs, avoiding
    any assumption that the mocap array order maps to anatomical arm names.
    """
    import numpy as np

    joints = np.asarray(static.human.sim_obj.joint_positions, dtype=float).copy()
    result = []

    def apply(values):
        static.human.set_joint_transform(list(values), static.offset, static.base)
        static.human.update()

    for hand in (0, 1):
        target = np.asarray(targets[hand], dtype=float)
        variables = []
        joint_groups = []
        for joint in chain_info["joint_slices"][hand]:
            if joint["count"] != 4:
                continue
            name = joint["name"].lower()
            # Rotating the EE's finger joint cannot move its own origin.
            if any(part in name for part in ("index", "middle", "ring", "pinky", "thumb")):
                continue
            start = joint["start"]
            weight = .22 if "collar" in name else .65 if "wrist" in name else 1.0
            joint_groups.append((start, name))
            variables += [(start, axis, weight) for axis in range(3)]
        if not variables:
            raise RuntimeError("No spherical native arm joints available for static IK")
        history = []
        apply(joints)
        for iteration in range(int(iterations)):
            actual = _measure_hands(static.human)[hand]
            error = target - actual
            distance = float(np.linalg.norm(error))
            history.append(distance)
            if distance <= tolerance:
                break
            columns = []
            for start, axis, _weight in variables:
                perturbed = joints.copy()
                perturbed[start:start+4] = _quaternion_increment(
                    joints[start:start+4], axis, epsilon)
                apply(perturbed)
                columns.append((_measure_hands(static.human)[hand] - actual) / epsilon)
            apply(joints)
            jacobian = np.stack(columns, axis=1)
            weights = np.asarray([value[2] for value in variables])
            weighted = jacobian * weights[np.newaxis, :]
            step = weights * (weighted.T @ np.linalg.solve(
                weighted @ weighted.T + np.eye(3)*(.025**2), error))
            # Scale the WHOLE update to limit every joint to <=0.20rad. Scaling
            # joints separately can destroy the Jacobian descent direction when
            # shoulder and elbow increments compensate one another.
            largest = max(float(np.linalg.norm(step[[
                i for i, variable in enumerate(variables) if variable[0] == start
            ]])) for start, _name in joint_groups)
            if largest > .20:
                step *= .20 / largest
            improved = False
            for fraction in (1., .5, .25, .1):
                candidate = joints.copy()
                for (start, axis, _weight), amount in zip(variables, step*fraction):
                    candidate[start:start+4] = _quaternion_increment(
                        candidate[start:start+4], axis, float(amount))
                apply(candidate)
                new_distance = float(np.linalg.norm(target - _measure_hands(static.human)[hand]))
                if new_distance < distance - 1e-6:
                    joints = candidate
                    improved = True
                    break
            if not improved:
                apply(joints)
                break
        apply(joints)
        result.append(dict(hand=hand, method="native_FK_finite_difference_damped_IK",
                           errors_m=history, iterations=len(history),
                           adjusted_native_joints=[name for _, name in joint_groups],
                           final_error_m=float(np.linalg.norm(
                               target-_measure_hands(static.human)[hand]))))
    static.joints = list(joints)
    static.apply()
    return result


def _merge_pose(env, center, hand_targets, *, human_uid=1,
                face_target=True, correction_rounds=4):
    """Combine independent reach samples while keeping one shared root pose."""
    import numpy as np
    import magnum as mn

    static = set_human_work_pose(env, center, human_uid=human_uid,
                                 face_target=face_target,
                                 allow_manual_fallback=False)
    human, controller = static.human, static.controller
    try:
        hand_data = getattr(controller, "hand_processed_data", {})
        if any(hand_data.get(name) is None for name in ("left_hand", "right_hand")):
            raise RuntimeError("Both native hand reach motions are required")
        sim = _sim(env)
        agent_name = sim.habitat_config.agents_order[human_uid]
        urdf_path = sim.habitat_config.agents[agent_name].articulated_agent_urdf
        indices, chain_info = _arm_slices(human, urdf_path)
        targets = [np.asarray(x, dtype=float) for x in hand_targets]
        requested = [x.copy() for x in targets]
        merged = list(static.joints)
        history = []
        best = None
        for iteration in range(int(correction_rounds) + 1):
            for hand in (0, 1):
                controller.reset(static.base)
                controller.calculate_stop_pose()
                controller.calculate_reach_pose(mn.Vector3(requested[hand]), index_hand=hand)
                sample = list(controller.joint_pose)
                for index in indices[hand]:
                    merged[index] = sample[index]
            static.joints = list(merged)
            static.apply()
            actual = _measure_hands(human)
            errors = [targets[h] - actual[h] for h in (0, 1)]
            distances = [float(np.linalg.norm(error)) for error in errors]
            history.append(dict(iteration=iteration, hand_distances_m=distances))
            score = max(distances)
            if best is None or score < best[0]:
                best = (score, list(merged))
            if score <= .015:
                break
            for hand in (0, 1):
                requested[hand] += errors[hand] * .8
                # Bounded compensation for shared-root differences, not a search
                # over robot actions or task success.
                offset = requested[hand] - targets[hand]
                length = float(np.linalg.norm(offset))
                if length > .20:
                    requested[hand] = targets[hand] + offset * (.20 / length)
        static.joints = best[1]
        static.apply()
        ik_result = _refine_native_hands(static, targets, chain_info)
        static.method = "native_reach_samples_plus_static_native_FK_arm_IK"
        static.details = dict(chain_info=chain_info, correction_history=history,
                              native_FK_IK=ik_result,
                              shared_root="midpoint_reach_pose")
        static.apply()
        return static
    except BaseException:
        static.restore()
        raise




# Absolute, fixed in advance: comfortably above ordinary float32 rotation
# roundoff, but not a fitted geometric tolerance or a normalization operation.
HEADING_RIGID_TOLERANCE = 1e-5


def _require_rigid_transform(value, label, diagnostics=None):
    import numpy as np
    info=dict(tolerance=HEADING_RIGID_TOLERANCE,status='CHECKING')
    if diagnostics is not None:diagnostics[label]=info
    def reject(reason):
        info.update(status='UNSUPPORTED_NONRIGID',reason=reason)
        raise RuntimeError('Proper rigid4x4 heading transform required: '+label+' / '+reason)
    try:M=np.asarray(value,dtype=float)
    except Exception as error:reject('numeric conversion '+repr(error))
    info['shape']=list(M.shape)
    if M.shape!=(4,4):reject('shape')
    info['finite']=bool(np.all(np.isfinite(M)))
    if not info['finite']:reject('nonfinite')
    R=M[:3,:3]
    info['homogeneous_bottom_max_error']=float(np.max(np.abs(M[3]-[0.,0.,0.,1.])))
    info['rotation_orthonormal_max_error']=float(np.max(np.abs(R.T@R-np.eye(3))))
    info['rotation_determinant']=float(np.linalg.det(R))
    info['determinant_plus1_error']=abs(info['rotation_determinant']-1.)
    if (not math.isfinite(info['rotation_determinant']) or
            max(info['homogeneous_bottom_max_error'],info['rotation_orthonormal_max_error'],
                info['determinant_plus1_error'])>HEADING_RIGID_TOLERANCE):reject('homogeneous/orthonormal/determinant')
    info['status']='PROPER_RIGID_WITHIN_FLOAT32_TOLERANCE'
    return info


def _heading_pose_snapshot(static, env, center):
    """Actual paused FK/ground diagnostics; foot points are not planted contacts."""
    import numpy as np
    import magnum as mn
    h=static.human;obj=h.sim_obj;sim=_sim(env)
    F=np.asarray(obj.transformation,dtype=float);B=np.asarray(h.base_transformation,dtype=float)
    O=np.asarray(h.offset_transform,dtype=float);C=np.asarray(h.offset_transform_base,dtype=float)
    a=np.asarray(h.base_pos,dtype=float);d=np.asarray(center,dtype=float)-a;d[1]=0.
    f=np.asarray(obj.transformation.transform_vector(mn.Vector3(0,0,1)),dtype=float);f[1]=0.
    dn=float(np.linalg.norm(d));fn=float(np.linalg.norm(f));yaw=float(h.base_rot)
    getter=np.asarray([math.cos(yaw),0.,-math.sin(yaw)])
    data=dict(F=F.tolist(),B=B.tolist(),O=O.tolist(),C=C.tolist(),base_anchor=a.tolist(),
        root_id=int(obj.object_id),root_rotation_xyzw=[float(v)for v in obj.rotation.vector]+[float(obj.rotation.scalar)],
        native_time=float(sim.get_world_time()),joints=[float(v)for v in obj.joint_positions],
        EE_world=[[float(v)for v in x]for x in _measure_hands(h)],
        root_positiveZ_planar=(f/fn).tolist()if fn>1e-12 else None,
        target_planar=(d/dn).tolist()if dn>1e-12 else None,root_planar_norm=fn,target_planar_norm=dn,
        base_rot_getter=yaw,getter_forward=getter.tolist(),
        getter_cosine=float(getter@(d/dn))if dn>1e-12 else None,
        root_cosine=float((f/fn)@(d/dn))if fn>1e-12 and dn>1e-12 else None,
        foot_links=[],foot_plant_verified=False,errors={})
    for link in obj.get_link_ids():
        name=obj.get_link_name(link);low=name.lower()
        if not any(k in low for k in ('foot','ankle','toe')):continue
        try:
            node=obj.get_link_scene_node(link);value=node.absolute_transformation
            M=np.asarray(value()if callable(value)else value,dtype=float)
            data['foot_links'].append(dict(link_id=int(link),name=name,world_transform=M.tolist(),
                position=M[:3,3].tolist(),point_scope='native link origin, not a sole contact'))
        except Exception as error:data['errors']['foot_'+str(link)]=repr(error)
    try:data['ground_navmesh_at_anchor']=[float(v)for v in sim.pathfinder.snap_point(mn.Vector3(a))]
    except Exception as error:data['errors']['ground_navmesh_at_anchor']=repr(error)
    return data


def _require_heading_snapshot(data):
    import numpy as np
    if data['errors'] or data['root_positiveZ_planar']is None or data['target_planar']is None:
        raise RuntimeError('Root heading/foot/ground measurement unavailable')
    names=[r['name'].lower()for r in data['foot_links']]
    if not any('left'in n or n.startswith('l_')for n in names)or not any('right'in n or n.startswith('r_')for n in names):
        raise RuntimeError('Actual left/right foot FK identities required; no guessed links')
    data['rigid_transform_validation']={}
    for key in ('F','B','C','O'):
        _require_rigid_transform(data[key],key,data['rigid_transform_validation'])
    values=[data[k]for k in ('F','B','O','C','base_anchor','EE_world','ground_navmesh_at_anchor','joints','base_rot_getter','native_time')]
    values += [row['world_transform']for row in data['foot_links']]
    if any(not np.all(np.isfinite(np.asarray(v,dtype=float)))for v in values):
        raise RuntimeError('Nonfinite native heading/FK/ground data')


def _align_root_heading_once(static, env, center, record, emit):
    """One analytic world-Y correction, stored before the sole final FK call."""
    import numpy as np
    import magnum as mn
    before=_heading_pose_snapshot(static,env,center);record['before_alignment']=before;emit(record)
    try:_require_heading_snapshot(before)
    finally:emit(record)
    f=np.asarray(before['root_positiveZ_planar']);d=np.asarray(before['target_planar'])
    delta=math.atan2(float(f[2]*d[0]-f[0]*d[2]),float(f@d))
    if not math.isfinite(delta):raise RuntimeError('Nonfinite analytic heading correction')
    B=mn.Matrix4(static.base);C=mn.Matrix4(static.human.offset_transform_base)
    F=mn.Matrix4(static.human.sim_obj.transformation);a=mn.Vector3(before['base_anchor'])
    record['composition_rigid_validation']={}
    try:
        for label,value in (('stored_B',B),('C',C),('F',F)):
            _require_rigid_transform(np.asarray(value),label,record['composition_rigid_validation'])
    finally:emit(record)
    rotation=mn.Matrix4.rotation_y(mn.Rad(delta))
    G=mn.Matrix4.from_(rotation.rotation(),a-rotation.transform_vector(a))
    expected=G@F
    offset=C@B.inverted()@expected
    try:
        for label,value in (('G',G),('expected_F1',expected),('stored_O1',offset)):
            _require_rigid_transform(np.asarray(value),label,record['composition_rigid_validation'])
    finally:emit(record)
    static.offset=offset
    static.base=B
    record.update(correction_count=1,delta_radians=float(delta),G=np.asarray(G).tolist(),
        expected_root=np.asarray(expected).tolist(),stored_base=np.asarray(B).tolist(),
        stored_offset=np.asarray(static.offset).tolist(),stage='OFFSET_STORED_BEFORE_FINAL_FK')
    static.apply()
    after=_heading_pose_snapshot(static,env,center);record['after_alignment']=after;emit(record)
    _require_heading_snapshot(after)
    root_error=float(np.max(np.abs(np.asarray(after['F'])-np.asarray(expected))))
    base_error=float(np.max(np.abs(np.asarray(after['B'])-np.asarray(B))))
    anchor_error=float(np.max(np.abs(np.asarray(after['base_anchor'])-np.asarray(before['base_anchor']))))
    record['roundtrip']=dict(root_max_error=root_error,base_max_error=base_error,anchor_max_error=anchor_error,
        requested_base_fixed=True,foot_plant_verified=False)
    emit(record)
    if max(root_error,base_error,anchor_error)>1e-5:
        raise RuntimeError('Analytic heading transform/anchor roundtrip failed')
    if before['native_time']!=after['native_time']:
        raise RuntimeError('Paused heading composition advanced native time')


def _merge_pose_heading_aligned_v1(env, center, hand_targets, *, human_uid=1,
                                  face_target=True, correction_rounds=4, diagnostic_sink=None):
    """Paused prerequisite only: one root correction before the same48 FK budget.

    The original _merge_pose remains selectable. Entry/exit motion is NOT
    implemented here, so this endpoint must never be used as a full work action.
    """
    import numpy as np
    import magnum as mn
    if not callable(diagnostic_sink):raise ValueError('Persistent heading diagnostic sink required')
    record=dict(version='workspace_root_heading_once_v1_paused_prerequisite',stage='STARTED',
        correction_count=0,final_FK_calls=0,final_FK_iterations_budget=48,transition_implemented=False,
        foot_plant_verified=False,targets=[[float(v)for v in x]for x in hand_targets])
    def emit(value):
        try:diagnostic_sink(value)
        except Exception as error:
            import json
            print('WORKSPACE_HEADING_DIAGNOSTIC_IO_ERROR '+repr(error),flush=True)
            print(json.dumps(value,default=str),flush=True)
    static=None;emit(record)
    try:
        static=set_human_work_pose(env,center,human_uid=human_uid,face_target=face_target,allow_manual_fallback=False)
        human,controller=static.human,static.controller
        record['restore_target']=dict(joints=[float(v)for v in static.original_joints],
            B=np.asarray(static.original_base).tolist(),O=np.asarray(static.original_offset).tolist())
        record['center']=[float(v)for v in center];emit(record)
        hand_data=getattr(controller,'hand_processed_data',{})
        if any(hand_data.get(n)is None for n in ('left_hand','right_hand')):
            raise RuntimeError('Both native hand reach motions are required')
        sim=_sim(env);agent_name=sim.habitat_config.agents_order[human_uid]
        indices,chain_info=_arm_slices(human,sim.habitat_config.agents[agent_name].articulated_agent_urdf)
        targets=[np.asarray(x,dtype=float)for x in hand_targets];requested=[x.copy()for x in targets]
        merged=list(static.joints);history=[];best=None
        for iteration in range(int(correction_rounds)+1):
            for hand in (0,1):
                controller.reset(static.base);controller.calculate_stop_pose()
                controller.calculate_reach_pose(mn.Vector3(requested[hand]),index_hand=hand)
                sample=list(controller.joint_pose)
                for index in indices[hand]:merged[index]=sample[index]
            static.joints=list(merged);static.apply();actual=_measure_hands(human)
            errors=[targets[h]-actual[h]for h in (0,1)];distances=[float(np.linalg.norm(e))for e in errors]
            history.append(dict(iteration=iteration,hand_distances_m=distances));score=max(distances)
            if best is None or score<best[0]:best=(score,list(merged))
            if score<=.015:break
            for hand in (0,1):
                requested[hand]+=errors[hand]*.8;offset=requested[hand]-targets[hand];length=float(np.linalg.norm(offset))
                if length>.20:requested[hand]=targets[hand]+offset*(.20/length)
        static.joints=best[1];static.apply()
        allowed={i for group in indices for i in group};nonarm=[i for i in range(len(static.joints))if i not in allowed]
        record['nonarm_indices']=nonarm;record['nonarm_before']=[float(human.sim_obj.joint_positions[i])for i in nonarm]
        _align_root_heading_once(static,env,center,record,emit)
        record['stage']='FINAL_FK_RUNNING';record['final_FK_calls']=1;emit(record)
        ik_result=_refine_native_hands(static,targets,chain_info,iterations=48)
        after=_heading_pose_snapshot(static,env,center);record['after_final_FK']=after
        record['nonarm_after']=[float(human.sim_obj.joint_positions[i])for i in nonarm]
        record['hand_errors_m']=[float(np.linalg.norm(a-b))for a,b in zip(_measure_hands(human),targets)]
        record['native_FK_IK']=ik_result;emit(record);_require_heading_snapshot(after)
        if record['nonarm_before']!=record['nonarm_after']:
            raise RuntimeError('Arm FK changed a non-arm native joint')
        if max(record['hand_errors_m'])>.12:raise RuntimeError('Aligned endpoint hand refit failed original .12m gate')
        before=record['before_alignment']
        record['final_FK_root_max_error']=float(np.max(np.abs(np.asarray(after['F'])-np.asarray(record['expected_root']))))
        if record['final_FK_root_max_error']>1e-5:raise RuntimeError('Final FK changed corrected root offset')
        if max(float(np.max(np.abs(np.asarray(after['B'])-np.asarray(record['stored_base'])))),
               float(np.max(np.abs(np.asarray(after['base_anchor'])-np.asarray(before['base_anchor'])))))>1e-5:
            raise RuntimeError('Final FK moved the fixed base/anchor')
        if after['native_time']!=before['native_time']:raise RuntimeError('Paused final FK advanced native time')
        static.method='workspace_root_heading_once_v1_paused_prerequisite'
        static.details=dict(chain_info=chain_info,correction_history=history,native_FK_IK=ik_result,heading_alignment=record)
        record['stage']='ENDPOINT_REFIT_AVAILABLE_ORIGINAL_FACING_GATE_STILL_REQUIRED';emit(record)
        return static
    except BaseException as error:
        record.update(stage='REJECTED',error=repr(error));emit(record)
        if static is not None:
            try:record['before_restore_on_failure']=_heading_pose_snapshot(static,env,center)
            except Exception as measurement:record['before_restore_error']=repr(measurement)
            try:
                static.restore();record['after_restore_on_failure']=_heading_pose_snapshot(static,env,center)
                _heading_restore_errors(record,record['after_restore_on_failure'])
            except Exception as restoration:record['restore_error']=repr(restoration)
            emit(record)
        raise



def _heading_restore_errors(record,after):
    import numpy as np
    target=record['restore_target']
    errors=dict(base=float(np.max(np.abs(np.asarray(after['B'])-np.asarray(target['B'])))),
        offset=float(np.max(np.abs(np.asarray(after['O'])-np.asarray(target['O'])))),
        joints=float(np.max(np.abs(np.asarray(after['joints'])-np.asarray(target['joints'])))))
    record['restoration_errors']=errors
    record['restoration_within_1e5']=max(errors.values())<=1e-5
    return errors
