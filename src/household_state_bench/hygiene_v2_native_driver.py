"""Opt-in native V2 scripted driver; imports execute no SDK, Env or model.

The ROOT owner creates and closes the independently gated full EveningCareWorld.
This driver reuses existing measured navigation/reach/placement primitives, not
the older workflow, schedule, gesture or model loop. Native feasibility remains
unverified until this new driver is actually run and its evidence inspected.
"""
import copy
import hashlib
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from dataclasses import asdict

from .hygiene_reference import (CONTROLS, HygieneReference, ROBOT_API_SOURCE_SHA256,
                                HUMAN_API_SOURCE_SHA256)
from .hygiene_task_driver import HygieneTaskDriver, GRASP_SHA
from .hygiene_v2_workflow import (ITEMS, WORKS, MAP, NEEDS, PHASES, STATION,
                                  EveningCareWorkflow, WorkEvidence)
from .hygiene_v2_private_policy import POLICIES, choose_human
from .hygiene_v2_spatial_access import EveningCareSpatialAccess, transport_intent, layout_rooms
from .hygiene_v2_motions import (BENT_PHASES, HELD_TOOLS, GARMENT_PARTS, CareContext,
    UnsupportedMotion, bend_targets, enter_basin_bend, execute_care_phase,
    execute_change_clothes, execute_bed_transition, bed_motion_contract,
    fit_native_bed_waypoints, native_bed_sample, validate_bed_samples,
    validate_clothing_evidence, _validate_bed_geometry, BED_EDGE_SEATED)

PROFILE = 'hygiene_evening_v2_native_driver_v1'
REFERENCE_TRANSPORT_PREFERENCE = 'robot_supply_human_used_towel_return_v1'
MOVABLE = ('face_towel', 'night_clothes_bundle')
RESIDENT = tuple(i for i in ITEMS if i not in MOVABLE)


class DriverBlocked(UnsupportedMotion):
    """Missing actual prerequisite; never a timer-based task completion."""


def finite(value, name='native time'):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite nonboolean '+name+' required')
    return float(value)


def validate_driver_plan(plan,layout=None,*,model_mode=False):
    from .hygiene_v3_robot_towel_release import PROFILE as TOWEL_RELEASE_PROFILE
    if plan.get('robot_towel_release_profile') not in (None,TOWEL_RELEASE_PROFILE):
        raise ValueError('Unknown explicitly versioned robot towel release profile')
    if plan.get('bed_rest_profile') not in (None,BED_EDGE_SEATED):
        raise ValueError('Unknown explicitly versioned bed-rest goal')
    expected='qwen' if model_mode else 'reference'
    if plan.get('native_driver_profile') != PROFILE or plan.get('mode') != expected:
        raise DriverBlocked('Explicit V2 driver mode/profile required; reference cannot silently run a model')
    if model_mode:
        from .hygiene_v2_qwen_driver import validate_model_controls
        validate_model_controls(plan)
    if plan.get('private_policy') not in POLICIES:
        raise ValueError('Explicit finite private human preference required')
    count = plan.get('control_budget')
    if type(count) is not int or count < 1:
        raise ValueError('Explicit positive resource control budget required')
    counts = plan.get('phase_sample_counts', {})
    if set(counts) != {p for phases in PHASES.values() for p in phases}:
        raise ValueError('Every declared phase needs an explicit sample count')
    if any(type(n) is not int or n < 3 for n in counts.values()):
        raise ValueError('At least three integer samples per phase, including bed rest')
    if counts['change_clothes']<4:
        raise ValueError('Dressing target path requires four or more declared samples')
    standby=plan.get('spatial_standby_floor_world_m',{})
    if (not standby or any(not isinstance(room,str) or not room for room in standby)
            or any(set(row)!={'0','1'} for row in standby.values())):
        raise ValueError('Both actor standbys in every declared current room must be explicitly frozen')
    if layout is not None and not layout_rooms(layout)<=set(standby):
        raise ValueError('Standby missing for an actual layout room, including the laundry receiver room')
    for row in standby.values():
        for point in row.values():
            if not isinstance(point,(list,tuple)) or len(point)!=3:
                raise ValueError('Explicit metric standby floor point required')
            for value in point:finite(value,'standby coordinate')
    return counts


def validate_phase_ack(evidence, phase, count, before, after, native_id=None):
    """Recompute path and clock evidence; a duration and True flag cannot pass."""
    from .hygiene_gestures import validate_motion_rows
    before, after = finite(before), finite(after)
    if after <= before or evidence.get('phase') != phase:
        raise DriverBlocked('Matching phase and positive actual native elapsed time required')
    rows = evidence.get('rows', [])
    if (evidence.get('measurement_source') != 'native_adapter'
            or evidence.get('trajectory_complete') is not True
            or evidence.get('work_pose_valid') is not True
            or evidence.get('samples') != count or len(rows) != count):
        raise DriverBlocked('Complete actual phase rows required')
    times = [finite(r.get('native_time_seconds')) for r in rows]
    if any(t <= before or t > after+1e-8 for t in times) or any(b <= a for a,b in zip(times,times[1:])):
        raise DriverBlocked('Actual phase rows must strictly advance within its measured interval')
    if native_id is not None and (type(native_id) is not int or native_id < 0
            or any(type(r.get('native_id')) is not int or r['native_id'] != native_id for r in rows)):
        raise DriverBlocked('Every held phase row requires its original actual native ID')
    metrics = validate_motion_rows(rows, CONTROLS['fit_tolerance_m'])
    return dict(phase=phase, samples=count, elapsed_native_seconds=after-before,
                measured_motion_verified=True, **metrics)


def acknowledge_use_grasp(flow, item, native_id):
    if (type(native_id) is not int or native_id != flow.native_ids[item]
            or flow.active_work is None or item not in NEEDS[flow.active_work]
            or flow.claims.get(item) != 'human_work' or flow.hands['human'] is not None
            or flow.support[item] != MAP[item][1]):
        raise DriverBlocked('Current work claim, original same ID and released use location required')
    flow.hands['human'] = item
    flow.support[item] = None
    flow.events.append(dict(kind='native_use_grasp_ack', item=item, native_id=native_id))


def acknowledge_use_release(flow, item, native_id, region, *, hand_empty, supported):
    if (type(native_id) is not int or native_id != flow.native_ids[item]
            or flow.claims.get(item) != 'human_work' or flow.hands['human'] != item
            or region != MAP[item][1] or hand_empty is not True or supported is not True):
        raise DriverBlocked('Same held work tool must be actually released at its unchanged use location')
    flow.hands['human'] = None
    flow.support[item] = region
    flow.events.append(dict(kind='native_use_release_ack', item=item, native_id=native_id, region=region))


def require_special_work(work, world, garment):
    if work not in ('ChangeClothes', 'Sleep'):
        return
    if (garment is None or set(getattr(garment, 'bindings', {})) != set(GARMENT_PARTS)
            or not callable(getattr(garment, 'visibility_probe', None))):
        raise DriverBlocked('Actual seven-part bone bindings and current render-evidence callback are absent')
    if work == 'Sleep':
        if getattr(garment, 'active', None) is not True:
            raise DriverBlocked('Current actually worn pajama representation is required')
        resolved = world.resolved_layout
        if not resolved.get('bed_geometry') or 'bedroom_bed' not in resolved.get('stations', {}):
            raise DriverBlocked('Reviewed measured mattress and entry approach are absent')


class _PrimitiveWorldView:
    """Task-local nav metadata only; delegate actual reads/mutations to one World."""
    def __init__(self, world):
        self._world = world
        self.layout = copy.deepcopy(world.layout)
        resolved = world.resolved_layout
        self.layout['approach_offsets_m'] = copy.deepcopy(resolved['region_approach_offsets_world_m'])
        for name,row in resolved['stations'].items():
            target = row['facing_target_world_m']
            self.layout['approach_offsets_m']['station:'+name] = {
                uid:[float(p['floor_request_world_m'][i])-float(target[i]) for i in range(3)]
                for uid,p in row['approaches'].items() if p is not None}
        start = list(world.actor(0).base_pos)
        self.layout['robot_initial_offset_m'] = [float(start[i])-float(world.work_center[i]) for i in range(3)]
        self.layout['robot_yaw_radians'] = float(world.actor(0).base_rot)
        for room in world.plan['spatial_standby_floor_world_m']:
            self.layout['approach_offsets_m']['spatial_standby:'+room]={'0':[0.,0.,0.],'1':[0.,0.,0.]}

    def __getattr__(self, name):
        return getattr(self._world, name)


class EveningCareNativeDriver(HygieneTaskDriver):
    """Call only after ROOT's full-world/provenance/GPU-lifetime launch gates.

    ``EveningCareNativeDriver(world, garment=prepared_native_representation).run()``
    The driver does not close the World, load Qwen, spawn props or correct poses.
    Without real garment rendering evidence, it stops explicitly at ChangeClothes.
    """
    def __init__(self, world, *, garment=None):
        self.counts = validate_driver_plan(world.plan,getattr(world,'layout',None),
                                          model_mode=getattr(self,'MODEL_MODE',False))
        if (getattr(world, 'geometry_survey_mode', None) is not False
                or world.profile != 'hygiene_evening_v2_native_scene_v1'
                or world.initialization_status != 'V2_INITIAL_SCENE_CONFIGURED_NOT_A_REFERENCE_RESULT'):
            raise DriverBlocked('A reviewed full V2 world is required; geometry-only output is not runnable')
        if not isinstance(world.flow, EveningCareWorkflow):
            raise DriverBlocked('Use the new eight-work workflow, never the old runner state')
        actual = {k:int(o.object_id) for k,o in world.items.items()}
        if set(actual) != set(ITEMS) or actual != world.flow.native_ids:
            raise DriverBlocked('All nine actual current tool IDs must match the frozen workflow')
        self.w, self.flow = _PrimitiveWorldView(world), world.flow
        self.policy = world.plan['private_policy']; self.budget = world.plan['control_budget']
        self.garment = garment; self.jobs = {}; self.actions = {0:'WAIT',1:'WAIT'}
        self.access = {0:None,1:None}; self.attachments = {}; self.pose_records = []
        self.motion_rows = {}; self.private_decisions = []; self.phase = None; self.finished = False
        self.phase_acks = []; self.work_acks = []; self.bend_acks = {}; self.bed_contract = None
        self.bed_evidence = None; self.bed_seated_pose = None; self.clothing_evidence = None; self.actual_work_clocks = []
        self.model_count = 0; self.client = None; self.own_feedback = []; self._native_helpers()
        (world.out/'private').mkdir(exist_ok=True)
        self.spatial=EveningCareSpatialAccess(self)

    def _native_helpers(self):
        # Same installed APIs as the preserved V24 motors; no old driver init.
        modules = {'mobile_manipulator.py':'habitat.articulated_agents.mobile_manipulator',
            'robots/spot_robot.py':'habitat.articulated_agents.robots.spot_robot',
            'manipulator.py':'habitat.articulated_agents.manipulator',
            'articulated_agent_base.py':'habitat.articulated_agents.articulated_agent_base',
            'humanoids/kinematic_humanoid.py':'habitat.articulated_agents.humanoids.kinematic_humanoid',
            'humanoid_rearrange_controller.py':'habitat.articulated_agent_controllers.humanoid_rearrange_controller',
            'humanoid_base_controller.py':'habitat.articulated_agent_controllers.humanoid_base_controller',
            'grasp_manager.py':'habitat.tasks.rearrange.rearrange_grasp_manager',
            'agent_manager.py':'habitat.tasks.rearrange.articulated_agent_manager',
            'relationships.py':'habitat.sims.habitat_simulator.kinematic_relationship_manager'}
        hashes = dict(ROBOT_API_SOURCE_SHA256, **HUMAN_API_SOURCE_SHA256)
        hashes.update({'grasp_manager.py':GRASP_SHA,
            'agent_manager.py':'0bb334978626c8d206149bbd54e02a68a920e2c61c15182eb5f45006439f2e00',
            'humanoid_base_controller.py':'62dbdd3c3dca7ea0c20155e6ea3c256a303a6cb78f3ca5377b06982e15b6da1e',
            'relationships.py':'d5b7af86a6a025502450c6ce57f6a3487bdd3d5cc1541df2e42395883e12a163'})
        loaded = {}
        for key,name in modules.items():
            module = importlib.import_module(name); path = Path(module.__file__).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
                raise DriverBlocked('Actual loaded motor API source differs: '+name)
            loaded[name] = dict(path=str(path), sha256=hashes[key])
        if (type(self.w.actor(0)) is not sys.modules[modules['robots/spot_robot.py']].SpotRobot
                or type(self.w.actor(1)) is not sys.modules[modules['humanoids/kinematic_humanoid.py']].KinematicHumanoid):
            raise DriverBlocked('Actual pinned native actor types differ')
        self.w.write('native_v2_driver_operational_apis.json', loaded)
        self.initial_rotations = {k:self.w.mn.Quaternion(v.rotation.vector,v.rotation.scalar) for k,v in self.w.items.items()}
        path = self.w.repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
        spec = importlib.util.spec_from_file_location('hygiene_v2_native_walk', path)
        module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
        self.walk = module._controller(self.w.env, 1)
        if type(self.walk) is not sys.modules[modules['humanoid_rearrange_controller.py']].HumanoidRearrangeController:
            raise DriverBlocked('Actual walking controller type differs')

    def added_fixture_boxes(self):
        result = []
        for key,row in self.w.layout['fixture_declarations'].items():
            if row['kind'] != 'floor': continue
            low,high = self.w.world_bounds(self.w.fixtures[key])
            result.append(dict(min_world=low.tolist(), max_world=high.tolist()))
        return result

    def sync_held(self):
        HygieneTaskDriver.sync_held(self)
        if self.garment is not None and self.garment.active:
            self.garment.sync()

    def acquire(self, uid, item, operation):
        from .native_mesh_frames import native_rows
        w,np = self.w,self.w.np; obj=w.items[item]; gm=w.grasp(uid)
        actor = 'human' if uid else 'robot'; expected=self.flow.native_ids[item]
        claim = 'human_work' if uid == 1 and self.flow.active_work is not None else actor
        if (self.flow.claims.get(item) != claim or int(obj.object_id) != expected
                or any(g.is_grasped for u,i,g in self.all_grasps() if u == uid)
                or any(g.is_grasped and int(g.snap_idx) == expected for u,i,g in self.all_grasps())):
            raise DriverBlocked('Exclusive current claim, empty actor slots and actual same ID required')
        error = float(np.linalg.norm(self.grip(item)-np.asarray(w.actor(uid).ee_transform(0).translation)))
        if not math.isfinite(error) or error > CONTROLS['fit_tolerance_m']:
            raise DriverBlocked('Actual hand has not reached original tool grip')
        relation = getattr(w.sim, 'kinematic_relationship_manager', None)
        if relation is not None and relation.relationship_graph.obj_to_children.get(expected):
            raise DriverBlocked('Tool has unexpected native relationship children')
        before=native_rows(obj.transformation); keep=w.actor(uid).ee_transform(0).inverted()@obj.transformation
        gm.snap_to_obj(expected,force=False)
        if not gm.is_grasped or int(gm.snap_idx) != expected:
            raise DriverBlocked('Actual same-ID native acquisition failed')
        gm._keep_T=w.mn.Matrix4(keep);gm.update_object_to_grasp()
        after=native_rows(obj.transformation); jump=max(abs(a-b) for ar,br in zip(before,after) for a,b in zip(ar,br))
        self.event('native_acquisition_measurement',actor=actor,item=item,native_id=expected,
                   before=before,after=after,force=False,max_transform_jump=jump,grip_to_EE_m=error)
        if not math.isfinite(jump) or jump > 1e-5:
            raise DriverBlocked('No-force acquisition changed actual object pose')
        self.attachments[uid]=(item,w.mn.Matrix4(keep))
        if claim == 'human_work': acknowledge_use_grasp(self.flow,item,expected)
        else: self.flow.acknowledge_grasp(actor,item,expected,actual_grasp_id=int(gm.snap_idx),grip_motion_verified=True)
        self.event('native_grasp_ack',actor=actor,item=item,operation=operation,native_id=expected,
                   actual_grasp_id=int(gm.snap_idx),force_grasp=False,physical_contact_validated=False)

    def release(self, uid, item, target, operation):
        from .native_mesh_frames import native_rows
        w=self.w;gm=w.grasp(uid);obj=w.items[item];expected=self.flow.native_ids[item]
        actor='human' if uid else 'robot'
        if not gm.is_grasped or int(gm.snap_idx) != expected or self.flow.hands[actor] != item:
            raise DriverBlocked('Actual held ID differs before release')
        before=native_rows(obj.transformation);gm.desnap(force=True)
        if any(g.is_grasped and int(g.snap_idx) == expected for u,i,g in self.all_grasps()):
            raise DriverBlocked('Released ID still held in a native slot')
        measured=w.support_evidence(item,target)
        self.event('native_release_measurement',actor=actor,item=item,native_id=expected,
            body_before_rows=before,body_after_rows=native_rows(obj.transformation),support=measured,
            pose_correction_after_release=False)
        if self.flow.claims.get(item) == 'human_work':
            acknowledge_use_release(self.flow,item,expected,target,hand_empty=not gm.is_grasped,supported=measured['verified'])
        else:
            self.flow.acknowledge_release(actor,item,expected,target,empty_native_hand=not gm.is_grasped,
                current_support_verified=measured['verified'],actual_carry_release_verified=True,corrected_pose_after_release=False)
        self.attachments.pop(uid);gm._keep_T=None
        self.event('native_release_ack',actor=actor,item=item,operation=operation,native_id=expected,
            native_hand_empty_after=not gm.is_grasped,support=measured,pose_correction_after_release=False)

    def start_transport(self, uid, action, item):
        if item not in MOVABLE:
            raise DriverBlocked('Resident tools stay at their real home/use location; no invented staging')
        target=transport_intent(self.flow,uid,action,item)['target']
        self.jobs[uid]=self.spatial.queue_transport(uid,action,item)
        self.access[uid]=dict(operation=action,item=item,target=target,physical_grant_pending=True)
        self.actions[uid]=action+' '+item
        self.event('actor_access_lease_started',actor_uid=uid,lease=dict(self.access[uid]))

    def nav(self,uid,target,region):
        if region=='internal_robot_initial_park' and uid in self.spatial.transfers:
            # The new authority owns real post-release clearance to the frozen
            # local-room standby. Do not perform the legacy global bathroom park
            # while still holding a bedroom destination lease.
            self.event('v2_post_release_clear_delegated',actor_uid=uid,
                       destination='declared current-room standby',physical_clear_still_required=True)
            return
        yield from HygieneTaskDriver.nav(self,uid,target,region)

    def transport(self, uid, action, item, target):
        from .hygiene_v3_robot_towel_release import PROFILE as TOWEL_RELEASE_PROFILE, place_towel_bottom_center
        if (uid,action,item,target)==(0,'RETURN_ITEM','face_towel','used_towel_receiver') and getattr(self.w,'plan',{}).get('robot_towel_release_profile')==TOWEL_RELEASE_PROFILE:
            # Same source navigation, grip, grasp and destination approach. Only
            # the final towel placement objective releases an unnecessary fixed
            # orientation; all original release/support guards remain active.
            yield from self.nav(0,self.grip(item),self.flow.support[item])
            self.actions[0]='REACH '+item
            yield from self.reach(0,self.grip(item));self.acquire(0,item,action)
            yield from self.nav(0,self.w.region[target]['anchor'],target)
            yield from place_towel_bottom_center(self,item,target)
            yield from self.nav(0,self.w.work_center,'internal_robot_initial_park')
            return
        # Legacy motor behavior is unchanged unless the new profile is explicit.
        yield from HygieneReference.transport(self,uid,action,item,target)

    def _station_nav(self, station):
        row=self.w.resolved_layout['stations'][station]
        yield from self.nav(1,self.w.np.asarray(row['facing_target_world_m']),'station:'+station)

    def _context(self, phase, item):
        w,np=self.w,self.w.np;human=w.actor(1);yaw=float(human.base_rot)
        pump=None;length=None
        if phase in ('cleanser_dispense','moisturizer_dispense'):
            pump=list(w.items[item].transformation.transform_point(w.mn.Vector3(w.anchor_body(item,'tip'))))
        elif phase == 'toothpaste_dispense':
            brush=w.items['toothbrush']
            pump=list(brush.transformation.transform_point(w.mn.Vector3(w.anchor_body('toothbrush','tip'))))
        elif phase == 'shampoo_dispense':
            pump=list(human.ee_transform(1).translation)
        if phase in ('shampoo_dispense','hair_dry_sweep'):
            tail='dispense_axis_tail' if phase=='shampoo_dispense' else 'air_axis_tail'
            length=float(np.linalg.norm(np.asarray(w.anchor_body(item,'tip'))-np.asarray(w.anchor_body(item,tail))))
        return CareContext(tuple(w.head_point()),(math.cos(yaw),0.,-math.sin(yaw)),
            tuple(w.resolved_layout['stations']['basin']['facing_target_world_m']),
            tuple(pump) if pump is not None else None,length)

    def _care(self, work):
        w=self.w;acks=[]
        for phase in PHASES[work]:
            item=HELD_TOOLS.get(phase)
            supported_item={'cleanser_dispense':'face_cleanser','moisturizer_dispense':'moisturizer'}.get(phase)
            if item:
                yield from self.nav(1,self.grip(item),MAP[item][1])
                self.actions[1]='REACH '+item;yield from self.reach(1,self.grip(item));self.acquire(1,item,'human_tool_use')
                # Dispense beside the resident brush from the actual paste
                # acquisition approach, already covered by this work lease.
                # A generic basin return moves away from that recipient. The
                # existing standing/held-tool/IK guards still qualify the phase.
                if phase!='toothpaste_dispense':
                    yield from self._station_nav(STATION[work])
            elif supported_item:
                yield from self.nav(1,w.region[MAP[supported_item][1]]['anchor'],MAP[supported_item][1])
            if phase in BENT_PHASES and not hasattr(self,'_v2_bend_goal'):
                yield from self._station_nav('basin')
                from .hygiene_standing_care import prepare_standing_care
                # The factory stop pose has raised visual feet.  Execute the
                # existing bounded floor anchoring before declaring head/torso
                # targets, and preserve that actual anchored start during bend.
                yield from prepare_standing_care(self)
                from .hygiene_v2_motions import _head_markers
                before_markers=_head_markers(w);context=self._context(phase,item)
                targets=bend_targets(before_markers[0],before_markers[2],context.forward_world,context.basin_world)
                bend=yield from enter_basin_bend(self,targets)
                if (bend['actual_head'][1] > float(before_markers[0][1])-.08
                        or bend['actual_upper_torso'][1] > float(before_markers[2][1])-.02):
                    raise DriverBlocked('Actual head/torso lowering evidence absent')
                self.bend_acks[work]=dict(bend,standing_head=list(before_markers[0]),standing_upper_torso=list(before_markers[2]))
            before=float(w.sim.get_world_time());context=self._context(phase,item or supported_item)
            evidence=yield from execute_care_phase(self,phase,context,item=item or supported_item,sample_count=self.counts[phase])
            after=float(w.sim.get_world_time());expected=self.flow.native_ids[item] if item else None
            ack=validate_phase_ack(evidence,phase,self.counts[phase],before,after,expected)
            raw_path=w.out/('motion_v2_'+phase+'.json')
            ack.update(raw_phase_path=str(raw_path),raw_phase_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest())
            if phase=='hair_dry_sweep':
                head=w.np.asarray(w.head_point());cosines=[]
                for row in evidence['rows']:
                    tip=w.np.asarray(row['actual'][:3]);tail=w.np.asarray(row['actual'][3:6])
                    air=tip-tail;aim=head-tip;den=float(w.np.linalg.norm(air)*w.np.linalg.norm(aim))
                    cosine=float(air@aim/den) if den>1e-10 else -1.
                    if not math.isfinite(cosine) or cosine < .90:raise DriverBlocked('Actual dryer nozzle axis is not directed at the current head')
                    cosines.append(cosine)
                ack.update(dryer_air_axis_verified=True,actual_air_head_cosines=cosines)
            acks.append(ack);self.phase_acks.append(ack);self.event('native_v2_phase_ack',work=work,evidence=ack)
            if item:yield from HygieneReference.release_used(self,item,MAP[item][1])
        yield from self.return_to_standing();self.__dict__.pop('_v2_bend_goal',None)
        return acks

    def _authorize_dressing(self, release):
        item='night_clothes_bundle';expected=self.flow.native_ids[item]
        if (self.flow.active_work != 'ChangeClothes' or self.flow.claims.get(item) != 'human_work'
                or self.flow.hands['human'] != item or release.get('native_id') != expected
                or release.get('same_native_id_released') is not True or release.get('dressing_motion_verified') is not True
                or any(g.is_grasped and int(g.snap_idx)==expected for u,i,g in self.all_grasps())):
            raise DriverBlocked('Measured dressing and actual release must precede the explicit representation')
        self.flow.hands['human']=None
        self.w.grasp(1)._keep_T=None
        result=dict(acknowledged_dressing_use=True,native_id=expected,actual_release_tick=self.w.tick,
                    final_work_not_committed=True,physical_cloth=False)
        self.event('native_dressing_use_authorized',evidence=result)
        return result

    def human_work(self, work):
        if not self.spatial.owns_work(work):
            raise DriverBlocked('Measured physical workstation grant must precede every human work claim')
        require_special_work(work,self.w,self.garment)
        self.flow.begin_work(work,STATION[work]);self.actions[1]='WORK '+work
        before=float(self.w.sim.get_world_time());start=self.w.tick
        yield from self._station_nav(STATION[work])
        extra={}
        if work == 'ChangeClothes':
            item='night_clothes_bundle';yield from self.nav(1,self.grip(item),MAP[item][1])
            yield from self.reach(1,self.grip(item));self.acquire(1,item,'human_dressing_use')
            raw=yield from execute_change_clothes(self,self.garment,sample_count=self.counts['change_clothes'],
                                                  authorize_representation=self._authorize_dressing)
            validate_clothing_evidence(raw);self.clothing_evidence=raw
            extra=dict(visual_clothing_transition_verified=True,bundle_consumption_after_release_verified=True)
        elif work == 'Sleep':
            geometry=self.w.resolved_layout['bed_geometry']
            entry=self.w.resolved_layout['stations']['bedroom_bed']['approaches']['1']['floor_request_world_m']
            self.bed_contract=bed_motion_contract(geometry,entry,bed_rest_profile=self.w.plan.get('bed_rest_profile'))
            self.bed_contract['garment_native_ids']=[int(b['native_object'].object_id) for b in self.garment.bindings.values()]
            waypoints=fit_native_bed_waypoints(self,self.bed_contract)
            raw=yield from execute_bed_transition(self,waypoints,self.bed_contract,rest_samples=self.counts['sleep'],garment=self.garment)
            validate_bed_samples(raw['rows'],self.bed_contract);self.bed_evidence=raw
            extra=dict(bed_pose_and_support_verified=True)
        else:
            phases=yield from self._care(work)
            extra=dict(bent_basin_pose_verified=work in self.bend_acks,
                dryer_air_axis_verified=work=='BlowDryHair' and all(p.get('dryer_air_axis_verified') is True for p in phases))
        elapsed=float(self.w.sim.get_world_time())-before
        hands=all(not g.is_grasped for u,i,g in self.all_grasps() if u==1)
        released=(self.clothing_evidence is not None and self.flow.hands['human'] is None) if work=='ChangeClothes' else all(
            self.w.supported(i,MAP[i][1]) for i in NEEDS[work])
        evidence=WorkEvidence(work,STATION[work],{i:self.flow.native_ids[i] for i in NEEDS[work]},PHASES[work],
            elapsed,True,hands,released,**extra)
        self.flow.complete_work(evidence)
        row=dict(work=work,start_tick=start,end_tick=self.w.tick,elapsed_native_seconds=elapsed,
                 native_ids=evidence.native_ids,phases=list(PHASES[work]),current_support_checked=True,
                 workflow_acknowledged=True,adapter_work_evidence=asdict(evidence),
                 medical_cleanliness_or_physiological_sleep=False)
        if work=='Sleep' and self.w.plan.get('bed_rest_profile')==BED_EDGE_SEATED:
            row.update(bed_rest_profile=BED_EDGE_SEATED,ultimate_rest_goal='BED_EDGE_SEATED_REST',
                lying_down_performed=False,physiological_sleep_validated=False)
        self.work_acks.append(row);self.event('native_v2_work_ack',evidence=row)
        self.w.write('native_v2_work_acks.json',self.work_acks)

    def schedule(self):
        self.schedule_robot()
        self.schedule_human()

    def schedule_robot(self):
        if 0 not in self.jobs and 0 not in self.spatial.clear_jobs:
            options=self.flow.helpful_transports()
            # A reference preference, not a capability restriction or model mask.
            # Actual release at the new hamper's inner bottom is still unverified
            # for the robot. The human may return the used towel; public robot
            # RETURN and the unchanged same-ID/support primitive remain available.
            choice=next((x for x in options if x[0]=='SUPPLY_ITEM' and x[1] in MOVABLE),None)
            from .hygiene_v3_robot_towel_release import PROFILE as TOWEL_RELEASE_PROFILE
            if choice is None and getattr(self.w,'plan',{}).get('robot_towel_release_profile')==TOWEL_RELEASE_PROFILE:
                choice=next((x for x in options if x==('RETURN_ITEM','face_towel')),None)
            self.private_decisions.append(dict(tick=self.w.tick,actor='robot',available_alternatives=[list(x) for x in options],
                selected=list(choice) if choice else None,reference_transport_preference=(getattr(self.w,'plan',{}).get('robot_towel_release_profile') or REFERENCE_TRANSPORT_PREFERENCE),
                private_not_model_input=True,not_unique_or_optimal_GT=True,public_capability_and_grammar_unchanged=True))
            if choice:self.start_transport(0,*choice)

    def schedule_human(self):
        if 1 not in self.jobs and 1 not in self.spatial.clear_jobs:
            choice=choose_human(self.flow,self.policy)
            self.private_decisions.append(dict(tick=self.w.tick,actor='human',selected=list(choice) if choice else None,
                                               private_policy=self.policy,private_not_model_input=True))
            if choice and choice[0]=='HUMAN_WORK':
                robot_access=getattr(self,'access',{}).get(0) or {}
                robot_busy=0 in self.jobs and robot_access.get('operation')!='WAIT'
                if choice[1]=='Sleep' and (robot_busy or 0 in self.spatial.clear_jobs or self.flow.transports
                        or any(g.is_grasped for u,i,g in self.all_grasps())):
                    # The fixed bed-motion bridge requires empty hands for both
                    # actors. Let the current real cleanup finish; do not abort
                    # or pretend an idle interval is bed-rest work.
                    # A literal WAIT (also the explicit rejection cooldown) is
                    # not partner transport and must not prevent going to bed.
                    self.actions[1]='WAIT current partner transport before bed transition'
                    return
                self.jobs[1]=self.spatial.queue_work(choice[1]);self.access[1]=dict(operation='human_work',work=choice[1],physical_grant_pending=True)
            elif choice and choice[0] in ('SUPPLY_ITEM','RETURN_ITEM'):self.start_transport(1,*choice)

    def terminal_snapshot(self):
        supports={i:self.w.supported(i,MAP[i][2]) for i in ITEMS if i!='night_clothes_bundle'}
        ids={i:int(self.w.items[i].object_id) for i in ITEMS}
        empty=all(not g.is_grasped for u,i,g in self.all_grasps())
        visual=False;rest=False
        if self.garment is not None and self.garment.active and self.clothing_evidence is not None:
            visual=len(self.garment.visibility())==len(GARMENT_PARTS)
        if self.bed_contract is not None and self.bed_evidence is not None and self.flow.resting_in_bed_verified:
            _validate_bed_geometry(native_bed_sample(self,self.bed_contract),self.bed_contract);rest=True
        idle=(not self.jobs and not any(self.access.values()) and self.spatial.idle()
              and getattr(self,'access_detour_owner',None) is None)
        passed=ids==self.flow.native_ids and self.flow.terminal(spatial_idle=idle,all_native_grippers_empty=empty,
            current_support_checks=supports,current_worn_visual_verified=visual,current_bed_rest_verified=rest)
        return dict(current_terminal_verified=passed,completed_works=sorted(self.flow.completed),current_supports=supports,
            native_ids=ids,all_native_slots_empty=empty,pending_jobs=list(self.jobs),access_leases=copy.deepcopy(self.access),
            spatial_idle=idle,current_worn_visual_verified=visual,current_bed_rest_verified=rest,
            tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),model_calls=0,training_steps=0)

    def preserve_evidence(self):
        self.w.write('workflow_v2_events.json',self.flow.events)
        self.w.write('native_v2_phase_acks.json',self.phase_acks)
        self.w.write('native_v2_work_acks.json',self.work_acks)
        self.w.write('native_v2_bend_acks.json',self.bend_acks)
        self.w.write('native_v2_motion_rows.json',self.motion_rows)
        self.w.write('native_v2_current_spatial_authority.json',self.spatial.snapshot())
        self.w.write('native_v2_partial_state.json',dict(completed=sorted(self.flow.completed),active_work=self.flow.active_work,
            support=dict(self.flow.support),claims=dict(self.flow.claims),hands=dict(self.flow.hands),transports=dict(self.flow.transports)))
        (self.w.out/'private').mkdir(exist_ok=True)
        self.w.write('private/native_v2_reference_decisions.json',dict(policy=self.policy,decisions=self.private_decisions,
            reference_transport_preference=(getattr(self.w,'plan',{}).get('robot_towel_release_profile') or REFERENCE_TRANSPORT_PREFERENCE),
            private_not_model_input=True,not_unique_or_optimal_GT=True,public_capability_and_grammar_unchanged=True))

    def run(self):
        terminal=None
        try:
            while self.w.tick < self.budget:
                self.schedule()
                self.spatial.step_jobs()
                if self.flow.completed==set(WORKS) and not self.jobs:
                    terminal=self.terminal_snapshot()
                    if terminal['current_terminal_verified']:self.finished=True;break
                    if not self.flow.helpful_transports():
                        raise DriverBlocked('All works ended but current terminal evidence fails; time cannot repair it')
                self.sync_held();self.w.step();self.sync_held()
                self.spatial.record_step()
                self.w.capture_frame(self.actions[0],self.phase or self.actions[1])
            terminal=terminal or self.terminal_snapshot()
            terminal['status']='CURRENT_TERMINAL_VERIFIED_PENDING_CLEANUP' if self.finished else 'INCOMPLETE_RESOURCE_BUDGET'
            terminal['resource_budget_is_not_task_deadline']=True
            self.w.current_terminal_verified=bool(self.finished and terminal['current_terminal_verified'])
            # The real World owns recording/terminal state, not the nav metadata view.
            self.w._world.current_terminal_verified=self.w.current_terminal_verified
            self.w.write('native_v2_reference_terminal.json',terminal)
            if not self.finished:raise DriverBlocked('Reference remains incomplete; preserve actual uncut evidence')
            return terminal
        except BaseException as error:
            self.w.write('native_v2_reference_error.json',dict(status='BLOCKED' if isinstance(error,UnsupportedMotion) else 'ERROR',
                error=repr(error),tick=self.w.tick,full_task_success=False,model_calls=0,training_steps=0))
            raise
        finally:self.preserve_evidence()

    def gesture(self, phase, item=None):
        raise DriverBlocked('Old gesture/FSM dispatch is disabled; use the frozen V2 motion adapter')
