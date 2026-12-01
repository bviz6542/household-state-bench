"""Seed-relative native arm authoring with measured anatomical guards.

This is authored kinematic presentation, not clinical joint-limit/contact
validation. Position targets default to the actual configured EE mapping;
shoulder/elbow/wrist anatomy is always measured at named native links. No
environment, physics step, model or native dependency is started on import.
"""
from copy import deepcopy
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET


def _v(v):
    v = tuple(float(x) for x in v)
    if len(v) != 3 or not all(math.isfinite(x) for x in v): raise ValueError('Finite three-vector required')
    return v
def _add(a,b): return tuple(x+y for x,y in zip(a,b))
def _sub(a,b): return tuple(x-y for x,y in zip(a,b))
def _mul(a,s): return tuple(x*s for x in a)
def _dot(a,b): return sum(x*y for x,y in zip(a,b))
def _cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def _norm(a): return math.sqrt(_dot(a,a))
def _unit(a):
    if _norm(a)<1e-8: raise ValueError('Degenerate native anatomical direction')
    return _mul(a,1./_norm(a))
def _q(q):
    q=tuple(float(x) for x in q); n=math.sqrt(sum(x*x for x in q))
    if len(q)!=4 or not all(math.isfinite(x) for x in q) or n<1e-10: raise ValueError('Finite nonzero xyzw quaternion required')
    return tuple(x/n for x in q)
def _qm(a,b): return _q((*_add(_add(_mul(b[:3],a[3]),_mul(a[:3],b[3])),_cross(a[:3],b[:3])),a[3]*b[3]-_dot(a[:3],b[:3])))
def _qi(q): return (-q[0],-q[1],-q[2],q[3])
def _axis_q(axis,angle): return (*_mul(_unit(axis),math.sin(angle/2)),math.cos(angle/2))
def _qlog(q):
    q=_q(q); q=tuple(-v for v in q) if q[3]<0 else q; n=_norm(q[:3])
    return (0.,0.,0.) if n<1e-10 else _mul(q[:3],2*math.atan2(n,q[3])/n)
def _qrotate(q,v):
    q=_q(q); t=_mul(_cross(q[:3],v),2.)
    return _add(v,_add(_mul(t,q[3]),_cross(q[:3],t)))
def quaternion_delta(seed,current): return _qlog(_qm(_qi(_q(seed)),_q(current)))
def _swing_twist(seed,current,axis):
    relative=_qm(_qi(_q(seed)),_q(current)); axis=_unit(axis)
    raw=(*_mul(axis,_dot(relative[:3],axis)),relative[3])
    twist=(0.,0.,0.,1.) if sum(x*x for x in raw)<1e-12 else _q(raw)
    return _qm(relative,_qi(twist)),twist
def swing_twist_degrees(seed,current,axis):
    swing,twist=_swing_twist(seed,current,axis)
    return math.degrees(_norm(_qlog(swing))),math.degrees(_norm(_qlog(twist)))
def _world(node):
    value=node.absolute_transformation; return value() if callable(value) else value
def _transform_vector(matrix,v):
    try: return _v(matrix.transform_vector(v))
    except TypeError:
        import magnum as mn
        return _v(matrix.transform_vector(mn.Vector3(v)))
def _transform_point(matrix,v):
    try: return _v(matrix.transform_point(v))
    except TypeError:
        import magnum as mn
        return _v(matrix.transform_point(mn.Vector3(v)))
def _rotation(matrix):
    columns=[_transform_vector(matrix,v) for v in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))]
    return tuple(tuple(columns[j][i] for j in range(3)) for i in range(3))
def _mv(matrix,v): return tuple(_dot(row,v) for row in matrix)
def _transpose(matrix): return tuple(zip(*matrix))
def _names(human): return {human.sim_obj.get_link_name(i).lower():int(i) for i in human.sim_obj.get_link_ids()}
def _position(human,link): return _v(_world(human.sim_obj.get_link_scene_node(link)).translation)


@dataclass(frozen=True)
class ArmLimits:
    minimum_elbow_bend_deg: float = 3.
    maximum_elbow_bend_deg: float = 145.
    minimum_seed_pole_cosine: float = .15
    maximum_shoulder_seed_delta_deg: float = 70.
    maximum_shoulder_elevation_deg: float = 145.
    maximum_elbow_off_hinge_deg: float = 5.
    maximum_forearm_axial_twist_deg: float = 70.
    maximum_wrist_swing_deg: float = 40.
    maximum_wrist_twist_deg: float = 45.
    maximum_foot_drift_m: float = .002


def arm_geometry(shoulder,elbow,wrist,seed_pole):
    """A mirrored elbow with the SAME wrist endpoint must fail the pole test."""
    shoulder,elbow,wrist=map(_v,(shoulder,elbow,wrist))
    upper,lower=_sub(elbow,shoulder),_sub(wrist,elbow)
    axis=_unit(_sub(wrist,shoulder)); radial=_sub(upper,_mul(axis,_dot(upper,axis)))
    expected=_sub(seed_pole,_mul(axis,_dot(seed_pole,axis)))
    bend=math.degrees(math.acos(max(-1.,min(1.,_dot(_unit(upper),_unit(lower))))))
    return dict(shoulder_world=list(shoulder),elbow_world=list(elbow),wrist_world=list(wrist),
        upper_arm_length_m=_norm(upper),forearm_length_m=_norm(lower),elbow_bend_degrees=bend,
        elbow_pole_world=list(_unit(radial)),seed_pole_cosine=_dot(_unit(radial),_unit(expected)),
        shoulder_elevation_degrees=math.degrees(math.acos(max(-1.,min(1.,_dot(_unit(upper),(0.,-1.,0.)))))))


def urdf_hand_axes(path,side):
    """Derive mirrored flexion directions from this rig's actual rest bones.

    This SMPL-X URDF has zero joint-origin RPY and uniform spherical limits.
    Those generic +/-pi/2 tags are NOT treated as anatomical elbow hinges.
    Thumb opposition is intentionally not guessed from a world/local axis.
    """
    root=path if isinstance(path,ET.Element) else ET.parse(str(path)).getroot()
    joints={j.attrib['name']:j for j in root.findall('joint')}
    def offset(name):
        origin=joints[side+'_'+name].find('origin')
        if any(abs(float(x))>1e-8 for x in origin.attrib.get('rpy','0 0 0').split()):
            raise ValueError('Nonzero native hand joint frames need explicit URDF retargeting')
        return _v(origin.attrib['xyz'].split())
    index,middle,pinky,thumb=(offset(n+'1') for n in ('index','middle','pinky','thumb'))
    normal=_unit(_cross(index,pinky))
    if _dot(normal,thumb)<0: normal=_mul(normal,-1.)
    axes={}
    for finger in ('index','middle','ring','pinky'):
        for number in (1,2,3):
            direction=offset(finger+str(min(3,number+1)))
            axes[side+'_'+finger+str(number)]=_unit(_cross(_unit(direction),normal))
    return dict(palmar_normal_wrist_local=list(normal),flexion_axes=axes,thumb_mode='native_seed_preserved',
                thumb_rest_offsets=[offset('thumb'+str(i)) for i in (1,2,3)],
                source='actual_URDF_zero_RPY_bone_geometry',finger_axes_are_not_guessed_local_Z=True)


def bounded_thumb_opposition(spec,grip_wrist_local,*,maximum_angles=(.60,.45,.25)):
    """Small absolute URDF-rest rotations toward the measured cylinder grip.

    Each axis is derived from that thumb bone and its actual target in the
    parent frame. There is no guessed X/Z opposition axis or seed accumulation.
    This geometric presentation does not certify skin/handle contact.
    """
    offsets=tuple(_v(v) for v in spec['thumb_rest_offsets']); target=_v(grip_wrist_local)
    caps=tuple(float(v)for v in maximum_angles)
    if len(caps)!=3 or not all(math.isfinite(v)and 0<=v<=1.2 for v in caps):raise ValueError('Three bounded finite thumb angles <=1.2 radians required')
    position=(0.,0.,0.); parent=(0.,0.,0.,1.); receipts=[]
    for i,cap in enumerate(caps):
        position=_add(position,_qrotate(parent,offsets[i]))
        bone=offsets[min(i+1,2)]; wanted=_qrotate(_qi(parent),_sub(target,position))
        direction,desired=_unit(bone),_unit(wanted); cross=_cross(direction,desired)
        angle=min(cap,math.acos(max(-1.,min(1.,_dot(direction,desired)))))
        axis=_unit(cross) if _norm(cross)>1e-8 else (0.,0.,1.)
        q=_axis_q(axis,angle if _norm(cross)>1e-8 else 0.)
        receipts.append(dict(number=i+1,axis=list(axis),absolute_angle_radians=angle if _norm(cross)>1e-8 else 0.,
            maximum_angle_radians=cap,quaternion=list(q)))
        parent=_qm(parent,q)
    tip=_add(position,_qrotate(parent,offsets[2]))
    return dict(channels=receipts,estimated_tip_wrist_local=list(tip),target_grip_wrist_local=list(target),
        estimated_tip_to_grip_m=_norm(_sub(tip,target)),physical_finger_contact_validated=False)


def natural_palm_frame(human,side='right',*,urdf_path=None,grip_fraction=None,palmar_offset_m=None,grip_mode=None):
    """Measured wrist/MCP frame, optionally an authored proximal-finger pocket.

    tool_cylinder extrapolates slightly past the middle MCP toward curled
    proximal fingers. It does not certify skin or shaft contact. The default,
    food-grip fraction and transport callers retain their prior geometry.
    """
    if grip_mode not in (None,'tool_cylinder')or(grip_mode=='tool_cylinder'and side!='right'):
        raise ValueError('Explicit right-hand tool_cylinder mode or unchanged default required')
    names=_names(human); wrist=names[side+'_wrist']; origin=_position(human,wrist)
    points={f:_position(human,names[side+'_'+f+'1']) for f in ('index','middle','pinky','thumb')}
    distal=_unit(_sub(points['middle'],origin)); across=_sub(points['index'],points['pinky'])
    across=_unit(_sub(across,_mul(distal,_dot(across,distal)))); normal=_unit(_cross(distal,across))
    rotation=_rotation(_world(human.sim_obj.get_link_scene_node(wrist)))
    expected=(_mv(rotation,urdf_hand_axes(urdf_path,side)['palmar_normal_wrist_local']) if urdf_path is not None
              else _sub(points['thumb'],origin))
    if _dot(normal,expected)<0: normal=_mul(normal,-1.); across=_mul(across,-1.)
    fraction=(1.02 if grip_mode=='tool_cylinder'else .90 if side=='right'else .55)if grip_fraction is None else float(grip_fraction)
    offset=(.023 if grip_mode=='tool_cylinder'else .012)if palmar_offset_m is None else float(palmar_offset_m)
    if not math.isfinite(fraction) or not 0<=fraction<=1.1:raise ValueError('Palm grip fraction must be finite and within 0..1.1 MCP lengths')
    if not math.isfinite(offset)or not 0<=offset<=.035:raise ValueError('Bounded finite palmar offset within 0..0.035m required')
    grip=_add(_add(origin,_mul(_sub(points['middle'],origin),fraction)),_mul(normal,offset))
    return dict(wrist_link_id=wrist,wrist_world=list(origin),mcp_world={k:list(v) for k,v in points.items()},
        distal_world=list(distal),palmar_normal_world=list(normal),across_world=list(across),grip_world=list(grip),
        grip_wrist_local=list(_mv(_transpose(rotation),_sub(grip,origin))),
        grip_middle_MCP_fraction=fraction,grip_palmar_offset_m=offset,grip_mode=grip_mode,
        grip_landmark_scope='Authored proximal-finger pocket; not skin/handle contact'if grip_mode else'Measured MCP-relative palm landmark; not skin/handle contact',
        source='actual_native_wrist_and_MCP_landmarks',physical_finger_contact_validated=False)


def tool_keep_from_palm(human,side,tool_rotation_world,tool_grip_local,*,urdf_path=None):
    """Return EE-local body rotation/translation; keep the actual native GM.

    Caller still compensates its native drawable/body frame for mesh grip data.
    No arbitrary tool rotation is forced back through the arm joints here.
    """
    palm=natural_palm_frame(human,side,urdf_path=urdf_path); hand=0 if side=='left' else 1
    ee=human.ee_transform(hand); inverse=_transpose(_rotation(ee))
    body_origin=_sub(palm['grip_world'],_mv(tool_rotation_world,_v(tool_grip_local)))
    return dict(rotation=tuple(tuple(_dot(row,column) for column in zip(*tool_rotation_world)) for row in inverse),
        translation=_mv(inverse,_sub(body_origin,_v(ee.translation))),palm=palm,
        active_ee_link_id=int(human.params.ee_links[hand]),physical_contact_validated=False)


def _calibrate(pose,seed,urdf_path,limits):
    human=pose.human; obj=human.sim_obj; names=_names(human); original=list(pose.joints)
    reference=dict(seed=list(seed),sides={},names=names,limits=limits,urdf_path=urdf_path,
        active_ee_links=[int(i) for i in human.params.ee_links],finger_receipts=[])
    try:
        pose.joints=list(seed);pose.apply()
        for side in ('left','right'):
            links={part:names[side+'_'+part] for part in ('shoulder','elbow','wrist')}; groups={}
            for part,link in links.items():
                if int(obj.get_link_num_joint_pos(link))!=4: raise ValueError('Actual spherical native arm joint required')
                groups[part]=dict(link=link,start=int(obj.get_link_joint_pos_offset(link)),name=side+'_'+part)
            s,e,w=(_position(human,links[p]) for p in ('shoulder','elbow','wrist'))
            direction=_unit(_sub(w,s)); pole=_unit(_sub(_sub(e,s),_mul(direction,_dot(_sub(e,s),direction))))
            hinge=_unit(_cross(_sub(e,s),_sub(w,e)))
            reference['sides'][side]=dict(links=links,groups=groups,seed_pole=pole,
                hinge_local=_mv(_transpose(_rotation(_world(obj.get_link_scene_node(links['elbow'])))),hinge),
                forearm_axis_local=_mv(_transpose(_rotation(_world(obj.get_link_scene_node(links['elbow'])))),_unit(_sub(w,e))),
                wrist_axis_local=_mv(_transpose(_rotation(_world(obj.get_link_scene_node(links['wrist'])))),_unit(_sub(w,e))))
        reference['feet']={n:_position(human,names[n]) for n in ('left_ankle','right_ankle') if n in names}
    finally:
        pose.joints=original;pose.apply()
    pose._v9_arm_reference=reference
    return reference


def _preset_fingers(pose,reference,modes):
    obj=pose.human.sim_obj; receipts=[]
    active=set(reference['active_ee_links'])
    for hand,mode in (modes or {}).items():
        if hand not in (0,1) or mode not in ('preserve','support','tool_grip','tool_cylinder','food_grip','open'): raise ValueError('Named bounded hand mode required')
        if mode=='tool_cylinder'and hand!=1:raise ValueError('Explicit right-hand authored cylinder preset required')
        side='left' if hand==0 else 'right'
        if mode in ('preserve','support'):
            receipts.append(dict(side=side,mode=mode,source='natural_SDK_seed_preserved',applied=[]));continue
        if reference['urdf_path'] is None: raise ValueError('Actual URDF required for anatomical finger preset')
        spec=urdf_hand_axes(reference['urdf_path'],side); applied=[]; skipped=[]
        for name,axis in spec['flexion_axes'].items():
            link=reference['names'][name];start=int(obj.get_link_joint_pos_offset(link))
            if int(obj.get_link_num_joint_pos(link))!=4: raise ValueError('Actual spherical native finger joint required')
            if link in active: skipped.append(name);continue
            number=int(name[-1]); angle=({'tool_grip':(.80,1.00,.50),'tool_cylinder':(.95,1.30,.75),'food_grip':(.45,.65,.35),'open':(.12,.12,.08)}[mode])[number-1]
            pose.joints[start:start+4]=list(_axis_q(axis,angle))
            applied.append(dict(name=name,start=start,axis=list(axis),absolute_angle_radians=angle))
        thumb=None
        if mode=='food_grip' or(mode in('tool_grip','tool_cylinder')and side=='right'):
            thumb=bounded_thumb_opposition(spec,natural_palm_frame(pose.human,side,urdf_path=reference['urdf_path'],
                grip_fraction=.8 if mode=='food_grip'else None,grip_mode='tool_cylinder'if mode=='tool_cylinder'else None)['grip_wrist_local'],
                maximum_angles=(.90,.55,.35)if mode=='tool_cylinder'else(.60,.45,.25))
            for channel in thumb['channels']:
                name=side+'_thumb'+str(channel['number']);link=reference['names'][name]
                if link in active: skipped.append(name);continue
                if int(obj.get_link_num_joint_pos(link))!=4: raise ValueError('Actual spherical thumb joint required')
                start=int(obj.get_link_joint_pos_offset(link));pose.joints[start:start+4]=channel['quaternion']
                applied.append(dict(name=name,start=start,axis=channel['axis'],absolute_angle_radians=channel['absolute_angle_radians'],maximum_angle_radians=channel['maximum_angle_radians']))
        receipts.append(dict(side=side,mode=mode,source='bounded_absolute_URDF_rest_flexion',applied=applied,
            skipped_active_ee_names=skipped,thumb_mode='URDF_target_directed_bounded_opposition' if thumb else 'SDK_seed_preserved_no_guessed_opposition',thumb=thumb))
    pose.apply();reference['finger_receipts']=receipts


def _attachment_specs(targets,tolerance):
    """Tool landmarks are always in the CURRENT active EE local frame."""
    if targets is None: return []
    if not isinstance(targets,dict): raise ValueError('Attachment targets must map hand indices to landmark lists')
    result=[]
    for hand,items in targets.items():
        if type(hand) is not int or hand not in (0,1) or not isinstance(items,(list,tuple)):
            raise ValueError('Attachment targets require hand 0/1 and explicit landmark lists')
        for index,item in enumerate(items):
            if not isinstance(item,dict) or not {'local_point','target_world'}<=set(item) or set(item)-{'local_point','target_world','weight','tolerance_m'}:
                raise ValueError('Attachment landmark requires local_point/target_world and optional weight/tolerance_m')
            weight=float(item.get('weight',1.));limit=float(item.get('tolerance_m',tolerance))
            if not math.isfinite(weight) or weight<=0 or not math.isfinite(limit) or not 0<limit<=.08:
                raise ValueError('Positive finite attachment weight and tolerance <=0.08m required')
            result.append(dict(hand=hand,index=index,local_point=_v(item['local_point']),target_world=_v(item['target_world']),weight=weight,tolerance_m=limit))
    return result


def _attachment_audit(human,specs):
    rows=[]
    for spec in specs:
        actual=_transform_point(human.ee_transform(spec['hand']),spec['local_point'])
        error=_norm(_sub(actual,spec['target_world']))
        rows.append(dict(spec,actual_world=list(actual),error_m=error,fit=error<=spec['tolerance_m'],
            active_ee_link_id=int(human.params.ee_links[spec['hand']])))
    return rows


def audit_natural_arms(pose,*,seed_joints=None,hand_targets=None,wrist_rotations=None,target_kind='active_ee',attachment_targets=None):
    """Read current FK only; never apply a pose, step time, or reconstruct seed."""
    reference=getattr(pose,'_v9_arm_reference',None)
    if reference is None: return dict(natural_arm_pose_valid=False,reason='missing_natural_seed_reference')
    if target_kind not in ('active_ee','anatomical_wrist'): raise ValueError('Explicit endpoint target kind required')
    if seed_joints is not None and list(seed_joints)!=reference['seed']:
        return dict(natural_arm_pose_valid=False,reason='seed_differs_from_frozen_natural_reference')
    human=pose.human;limits=reference['limits']; sides=[];valid=list(map(int,human.params.ee_links))==reference['active_ee_links']
    for hand,side in enumerate(('left','right')):
        ref=reference['sides'][side]; links=ref['links'];s,e,w=(_position(human,links[p]) for p in ('shoulder','elbow','wrist'))
        try: row=arm_geometry(s,e,w,ref['seed_pole'])
        except ValueError as error: sides.append(dict(side=side,anatomy_valid=False,reason=str(error)));valid=False;continue
        deltas={}
        for part,group in ref['groups'].items():
            start=group['start'];deltas[part]=math.degrees(_norm(quaternion_delta(reference['seed'][start:start+4],pose.joints[start:start+4])))
        eg=ref['groups']['elbow']['start'];wg=ref['groups']['wrist']['start']
        elbow_swing,forearm_twist=_swing_twist(reference['seed'][eg:eg+4],pose.joints[eg:eg+4],ref['forearm_axis_local'])
        off_hinge,hinge_delta=swing_twist_degrees((0.,0.,0.,1.),elbow_swing,ref['hinge_local'])
        pronation=math.degrees(_norm(_qlog(forearm_twist)))
        swing,twist=swing_twist_degrees(reference['seed'][wg:wg+4],pose.joints[wg:wg+4],ref['wrist_axis_local'])
        anatomical=(limits.minimum_elbow_bend_deg<=row['elbow_bend_degrees']<=limits.maximum_elbow_bend_deg
            and row['seed_pole_cosine']>=limits.minimum_seed_pole_cosine and deltas['shoulder']<=limits.maximum_shoulder_seed_delta_deg
            and row['shoulder_elevation_degrees']<=limits.maximum_shoulder_elevation_deg
            and off_hinge<=limits.maximum_elbow_off_hinge_deg and pronation<=limits.maximum_forearm_axial_twist_deg
            and swing<=limits.maximum_wrist_swing_deg and twist<=limits.maximum_wrist_twist_deg)
        endpoint=_v(human.ee_transform(hand).translation) if target_kind=='active_ee' else w
        error=None if hand_targets is None else _norm(_sub(endpoint,_v(hand_targets[hand])))
        row.update(side=side,anatomy_valid=bool(anatomical),seed_joint_delta_degrees=deltas,elbow_off_hinge_degrees=off_hinge,
            elbow_hinge_delta_degrees=hinge_delta,forearm_axial_twist_degrees=pronation,
            forearm_axial_twist_signed_degrees=math.degrees(_dot(_qlog(forearm_twist),ref['forearm_axis_local'])),
            wrist_seed_swing_degrees=swing,wrist_seed_twist_degrees=twist,actual_target_endpoint_world=list(endpoint),hand_target_error_m=error,
            active_ee_link_id=int(human.params.ee_links[hand]),active_ee_name=human.sim_obj.get_link_name(human.params.ee_links[hand]))
        if wrist_rotations is not None and hand in wrist_rotations:
            actual=_rotation(_world(human.sim_obj.get_link_scene_node(links['wrist'])))
            cosine=(sum(actual[i][j]*float(wrist_rotations[hand][i][j]) for i in range(3) for j in range(3))-1.)/2
            row['requested_named_wrist_orientation_error_degrees']=math.degrees(math.acos(max(-1.,min(1.,cosine))))
        sides.append(row);valid=valid and anatomical
    feet=max([_norm(_sub(_position(human,reference['names'][n]),p)) for n,p in reference['feet'].items()]+[0.])
    anatomy=bool(valid and feet<=limits.maximum_foot_drift_m)
    fits=hand_targets is None or all(row.get('hand_target_error_m',float('inf'))<=reference.get('tolerance',.055) for row in sides)
    attachments=_attachment_audit(human,_attachment_specs(attachment_targets,reference.get('tolerance',.055)))
    attachment_fit=all(row['fit'] for row in attachments)
    return dict(natural_arm_pose_valid=bool(anatomy and fits and attachment_fit),anatomy_valid=anatomy,hand_target_fit=bool(fits),target_kind=target_kind,sides=sides,
        attachment_target_fit=attachment_fit,attachment_targets=attachments,attachment_target_errors_m=[row['error_m'] for row in attachments],
        attachment_target_frame='actual_active_EE_local',attachment_targets_provided=attachment_targets is not None,
        foot_anchor_max_drift_m=feet,fingers=deepcopy(reference['finger_receipts']),
        finger_channels=[deepcopy(channel) for preset in reference['finger_receipts'] for channel in preset.get('applied',[])],
        scope='Authored seed-relative anatomy envelope; not clinical limits or finger-contact validation')


def refine_natural_arms(pose,hand_targets,*,wrist_rotations=None,seed_joints=None,finger_modes=None,
                        target_kind='active_ee',urdf_path=None,iterations=48,tolerance=.055,strict=False,attachment_targets=None,initial_joints=None):
    """Natural SDK seed + shoulder3/elbow2/wrist3 FK fit; root/legs untouched.

    Wrist rotations refer to NAMED anatomical wrists and are soft goals only.
    Positional targets explicitly refer to active EEs or named wrists. Tool
    Attachment landmarks constrain actual active-EE-local tool points, allowing
    unconstrained axial twist rather than imposing an arbitrary full rotation.
    Their weights affect fitting only; each physical error is audited separately.
    initial_joints warm-starts arms only; the original SDK reference, body/legs,
    seed regularization and every anatomical limit remain unchanged.
    """
    import numpy as np
    if target_kind not in ('active_ee','anatomical_wrist') or len(hand_targets)!=2: raise ValueError('Two explicit hand targets required')
    if not math.isfinite(float(tolerance)) or not 0<float(tolerance)<=.08 or type(iterations) is not int or not 1<=iterations<=100:
        raise ValueError('Bounded positive arm-fit tolerance/iteration count required')
    targets=np.asarray([_v(v) for v in hand_targets]); original=list(pose.joints)
    attachments=_attachment_specs(attachment_targets,float(tolerance))
    reference=getattr(pose,'_v9_arm_reference',None)
    if reference is None: reference=_calibrate(pose,original if seed_joints is None else list(seed_joints),urdf_path,ArmLimits())
    elif seed_joints is not None and list(seed_joints)!=reference['seed']: raise ValueError('Natural seed must remain frozen across keyframes')
    reference['tolerance']=float(tolerance)
    seed=reference['seed'];blocks=[]
    for side in ('left','right'):
        ref=reference['sides'][side];variables=[]
        for part in ('shoulder','elbow','wrist'):
            axes=[('elbow_hinge',ref['hinge_local']),('forearm_twist',ref['forearm_axis_local'])] if part=='elbow' else [('rotation',a)for a in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))]
            variables.extend((ref['groups'][part]['start'],axis,kind,ref) for kind,axis in axes)
        blocks.append(variables)
    def apply(values): pose.joints=list(values);pose.apply()
    def increment(values,variable,amount):
        start,axis,kind,ref=variable;result=values.copy()
        if kind=='elbow_hinge':
            # Keep hinge motion before axial twist: seed * hinge * pronation.
            # Rotating the already-pronated local hinge directly would create
            # forbidden lateral elbow swing and stall at the out-of-plane cap.
            swing,twist=_swing_twist(seed[start:start+4],result[start:start+4],ref['forearm_axis_local'])
            result[start:start+4]=_qm(_qm(_qm(seed[start:start+4],swing),_axis_q(axis,amount)),twist)
        else:result[start:start+4]=_qm(_q(result[start:start+4]),_axis_q(axis,amount))
        return result
    def residual(only_hand=None):
        values=[]
        for hand,side in enumerate(('left','right')):
            if only_hand is not None and hand!=only_hand:continue
            ref=reference['sides'][side];link=ref['links']['wrist'];matrix=_world(pose.human.sim_obj.get_link_scene_node(link))
            point=_v(pose.human.ee_transform(hand).translation) if target_kind=='active_ee' else _v(matrix.translation)
            values.extend(_sub(point,targets[hand]))
            if wrist_rotations is not None and hand in wrist_rotations:
                values.extend(.020*(np.asarray(_rotation(matrix))-np.asarray(wrist_rotations[hand])).reshape(-1))
            for group in ref['groups'].values():
                start=group['start'];values.extend(_mul(quaternion_delta(seed[start:start+4],pose.joints[start:start+4]),.025))
        for spec in attachments:
            if only_hand is not None and spec['hand']!=only_hand:continue
            point=_transform_point(pose.human.ee_transform(spec['hand']),spec['local_point'])
            values.extend(_mul(_sub(point,spec['target_world']),spec['weight']))
        return np.asarray(values,dtype=float)
    apply(seed)
    baseline=audit_natural_arms(pose,target_kind=target_kind)
    if not baseline['anatomy_valid']:
        apply(original);return dict(natural_arm_pose_valid=False,anatomy_valid=False,reason='natural_seed_fails_anatomical_envelope',baseline=baseline)
    joints=np.asarray(seed,dtype=float);warm_used=False;warm_reason=None
    if initial_joints is not None:
        initial=list(initial_joints)
        if len(initial)!=len(seed) or not all(math.isfinite(float(v))for v in initial):
            raise ValueError('Warm-start joints must match the finite original SDK joint vector')
        candidate=joints.copy()
        for side in ('left','right'):
            for group in reference['sides'][side]['groups'].values():
                start=group['start'];candidate[start:start+4]=_q(initial[start:start+4])
        apply(candidate)
        if audit_natural_arms(pose,target_kind=target_kind)['anatomy_valid']:
            joints=candidate;warm_used=True
        else:warm_reason='initial_arm_pose_fails_original_anatomical_envelope';apply(joints)
    history=[];epsilon=.006;coordinate_fallback_blocks=0;coordinate_fallback_updates=0
    for _ in range(int(iterations)):
        actual=residual();history.append(float(np.linalg.norm(actual)))
        if history[-1]<1e-7: break
        improved=False
        # Independent residuals/line searches keep a saturated right wrist
        # from rejecting otherwise valid improvements to the left arm.
        for hand,variables in enumerate(blocks):
            actual=residual(hand);score=float(np.linalg.norm(actual));columns=[]
            for variable in variables:
                apply(increment(joints,variable,epsilon));columns.append((residual(hand)-actual)/epsilon)
            apply(joints);jacobian=np.stack(columns,axis=1)
            step=-np.linalg.solve(jacobian.T@jacobian+np.eye(len(variables))*.025**2,jacobian.T@actual)
            if np.max(np.abs(step))>.10: step*=.10/np.max(np.abs(step))
            accepted=False
            for fraction in (1.,.5,.25,.125):
                trial=joints.copy()
                for variable,amount in zip(variables,step*fraction):trial=increment(trial,variable,float(amount))
                apply(trial);row=audit_natural_arms(pose,target_kind=target_kind)
                if row['anatomy_valid'] and np.linalg.norm(residual(hand))<score-1e-8:
                    joints=trial;improved=True;accepted=True;break
            if not accepted:
                apply(joints);coordinate_fallback_blocks+=1
                # A coupled descent step can hit a single wrist boundary while
                # valid shoulder/forearm motion remains. Recompute one scalar
                # descent direction at a time and retain the same global guards.
                for variable in variables:
                    actual=residual(hand);score=float(np.linalg.norm(actual))
                    apply(increment(joints,variable,epsilon));derivative=(residual(hand)-actual)/epsilon;apply(joints)
                    amount=-float(derivative@actual)/(float(derivative@derivative)+.025**2)
                    amount=max(-.10,min(.10,amount));updated=False
                    for fraction in (1.,.5,.25,.125):
                        trial=increment(joints,variable,amount*fraction);apply(trial)
                        if audit_natural_arms(pose,target_kind=target_kind)['anatomy_valid'] and np.linalg.norm(residual(hand))<score-1e-8:
                            joints=trial;improved=True;updated=True;coordinate_fallback_updates+=1;break
                    if not updated:apply(joints)
        if not improved:break
    _preset_fingers(pose,reference,finger_modes)
    audit=audit_natural_arms(pose,hand_targets=hand_targets,wrist_rotations=wrist_rotations,target_kind=target_kind,attachment_targets=attachment_targets)
    fit=all(row.get('hand_target_error_m',float('inf'))<=float(tolerance) for row in audit['sides'])
    audit.update(hand_target_fit=bool(fit),natural_arm_pose_valid=bool(audit['anatomy_valid'] and fit and audit['attachment_target_fit']),weighted_error_history=history,
        method='independent_arm_block_FK_shoulder3_elbow_hinge_and_forearm_axial_twist_wrist3_with_hard_anatomical_guards',
        optimizer_block_sizes=[len(v)for v in blocks],forearm_axial_twist_limit_degrees=reference['limits'].maximum_forearm_axial_twist_deg,
        coordinate_fallback_blocks=coordinate_fallback_blocks,coordinate_fallback_updates=coordinate_fallback_updates,
        warm_start_requested=initial_joints is not None,warm_start_used=warm_used,warm_start_fallback_reason=warm_reason,
        warm_start_changes_arm_joints_only=True,original_SDK_reference_preserved=True,
        requested_wrist_rotations_are_soft=True,hand_target_tolerance_m=float(tolerance),physics_steps=0)
    if strict and not audit['natural_arm_pose_valid']: apply(original);raise RuntimeError('Natural anatomical reach cannot meet declared target')
    return audit
