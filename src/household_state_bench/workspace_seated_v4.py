"""Versioned seated workstation, reusing the measured V15 transport engine.

Explicit constructor only. No model, simulator or downloads at import time.
V2/V15 definitions and recorded runs remain unchanged.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from .workspace_native import WorkspaceWorld
from .workspace_useframe_v3_r15 import WorkspaceUseFrameWorld as PriorWorld
from .workspace_seated_state_v4 import native_state, controllers, PlanningSnapshot, sensor_nodes
from .workspace_transitions import (InteractionLeases, PlanningClock, TOL, LIMITS,
    deltas, rigid, interpolate_joints, check_interval, require_remaining)
from .workspace_gait_v8 import interpolate_rigid, control_joints
from .workspace_seated_flow_v4 import SeatedWorkspaceWorkflow, ITEMS, WORK_ITEM, DURATIONS

VERSION = 'workspace_seated_save_dock_resume_v4'
PROFILE = 'benchmark/scenarios/workspace_relocation_v4/definition.json'
PROTOCOL = 'benchmark/scenarios/workspace_relocation_v4/inference_protocol.json'


def seated_path(start, goal, groups, minimum_intervals=60):
    """One bounded continuous sit/stand curve, sized before real execution."""
    import numpy as np
    values = deltas(start, goal, groups)
    n = max(minimum_intervals, math.ceil(2*max(values[k]/LIMITS[k] for k in LIMITS)))
    if n > 80:
        raise RuntimeError('Declared sit/stand curve exceeds80 intervals')
    if np.max(np.abs(np.asarray(start['C'])-goal['C'])) > TOL:
        raise RuntimeError('Native constant frame changed while authoring a seat')
    states = []
    for i in range(n+1):
        # Smooth start/stop; each actual FK interval is still checked.
        t=i/n; a=t*t*(3-2*t)
        F=interpolate_rigid(start['F'],goal['F'],a)
        B=interpolate_rigid(start['B'],goal['B'],a)
        O=np.asarray(start['C'])@np.linalg.inv(B)@F
        q=control_joints(interpolate_joints(start['q'],goal['q'],groups,a),groups)
        states.append(dict(index=i,alpha=a,barrier=i==n,F=F.tolist(),B=B.tolist(),O=rigid(O).tolist(),C=deepcopy(start['C']),q=q))
    return dict(N=n,L=n,planned_states=n+1,endpoint_deltas=values,states=states,
                contact='UNVALIDATED',force='UNVALIDATED')


class SeatedWorkspaceWorld(PriorWorld):
    VERSION = VERSION
    PROFILE = PROFILE
    PROTOCOL = PROTOCOL
    VIEWER_TITLE = 'Workspace seated V4 | SCRIPTED REFERENCE'
    FLOW_TYPE = SeatedWorkspaceWorkflow
    WORK_COUNT = 3
    PUBLIC_IDS = list(ITEMS)+['old_desk','new_desk','monitor','human','robot']

    def __init__(self,repo,runtime,out,seed,private_policy='prepare_first',*,controls,mode='reference'):
        assert mode=='reference', 'Validate complete new reference before model execution'
        profile=json.loads((Path(repo)/self.PROFILE).read_text(encoding='utf-8'))
        assert profile['version']==self.VERSION and controls['version']==self.VERSION
        assert hashlib.sha256(Path(runtime).read_bytes()).hexdigest()==controls['runtime_sha256']
        for path,digest in controls['source_sha256'].items():
            p=(Path(repo)/path).resolve()
            assert p.is_relative_to(Path(repo).resolve()) and hashlib.sha256(p.read_bytes()).hexdigest()==digest,path
        self.configured=False;self.transition_enabled=False;self.profile=profile
        self.mode=mode;self.robot_client=None;self.policy_requests=0
        self.decisions=[];self.robot_feedback=[];self.robot_pending=None
        self.release_support_records=[];self.max_decisions=128;self.wait_intervals=10
        self.controls=deepcopy(controls);self._operator_phase=None;self._operator_started=None
        self._operator_heartbeat('CONSTRUCTING_SEATED_V4')
        # Reuse original validated assets/API/scaffold construction, with no task
        # interval or action between old staging and the declared new layout.
        WorkspaceWorld.__init__(self,repo,runtime,out,seed,'prepare_first',300.,'root_heading_once_v1')
        self.dt=float(profile['timing']['native_interval_seconds'])
        self.items['usb_dock']=self.context.pop('usb_dock')
        self.grip_anchors['usb_dock']=[0.,.015,0.]
        self.flow=self.FLOW_TYPE(private_policy)
        self.initial_ids={k:int(o.object_id)for k,o in self.items.items()};self.flow.bind(self.initial_ids)
        self.flow.time=float(self.sim.get_world_time())
        self.anchors=deepcopy(profile['anchors_world_xz_offsets'])
        self.configured=True
        for key in ITEMS:self.place_item(key,'old_desk')
        self.place_at(self.context['monitor'],'new_desk',[-.12,.17],math.pi)
        self.source_chair=self.spawn('chair','source_chair')
        self.chairs={'old_desk':self.source_chair,'new_desk':self.chair};self.seats={}
        for station,chair in self.chairs.items():
            x,z=profile['chair_offsets_world_xz'][station]
            yaw=math.pi if station=='old_desk'else 0.
            chair.motion_type=self.hs.physics.MotionType.KINEMATIC
            chair.rotation=self.mn.Quaternion.rotation(self.mn.Rad(yaw),self.mn.Vector3.y_axis())
            c=self.centers[station]
            expected=self.np.asarray([c[0]+x,.002,c[2]+z])
            chair.translation=self.mn.Vector3(expected)
            if self.np.max(self.np.abs(self.np.asarray(chair.translation)-expected))>1e-5:raise RuntimeError('Authored chair placement ignored by native object')
            chair.motion_type=self.hs.physics.MotionType.STATIC
            self.seats[station]=self.np.asarray(chair.transformation.transform_point(self.mn.Vector3(0.,.46934287462891366,.08)))
        settings=self.hs.NavMeshSettings();settings.set_defaults()
        settings.agent_radius=.25;settings.agent_height=1.5;settings.agent_max_climb=.20;settings.include_static_objects=True
        if not self.sim.recompute_navmesh(self.sim.pathfinder,settings):raise RuntimeError('Seated layout navmesh failed')
        self.interactions=InteractionLeases();self.transition=None
        self.transition_records=[];self.planning_records=[];self.runtime_version=self.VERSION
        self.set_ground(1,self.route(1,self.focus('save_session'))[-1],self.focus('save_session'))
        self.set_ground(0,self.route(0,self.items['usb_cable'].translation)[-1],self.items['usb_cable'].translation)
        self.transition_enabled=True;self.seated_finished=False;self.captured_work_samples=set()
        self.previous_human=native_state(self);controllers(self)
        from functools import partial
        from .workspace_camera_v10 import candidates
        self.capture_views=partial(self.capture_views,camera_candidate_factory=candidates)
        self.write('seated_profile.json',profile);self.write('execution_controls.json',controls)
        self.write('seated_initial_geometry.json',dict(items=self.object_audit(),seats={k:v.tolist()for k,v in self.seats.items()},
            logical_instances=10,unique_templates=8,new_task_movable=5,work_count=self.WORK_COUNT,chair_contact_validated=False))
        layout=self.layout_audit();self.write('seated_initial_layout.json',layout)
        if layout['conservative_visual_AABB_overlaps']:raise RuntimeError('New initial tabletop geometry overlaps')
        config=json.loads((self.out/'run_config.json').read_text(encoding='utf-8'))
        config['constructor_lineage']={k:config.get(k)for k in('stage','runtime_version','pose_transition_implemented')}
        config.update(stage='NEW_SEATED_WORKSPACE_REFERENCE_V4',runtime_version=self.VERSION,controller='reference',
            logical_instances=10,movable_instances=5,chair_instances=2,human_work_count=self.WORK_COUNT,
            requested_native_interval=self.dt,video_fps=round(1/self.dt),pose_transition_implemented=True,native_ready=False)
        self.write('run_config.json',config)
        self._operator_heartbeat('IDLE')

    def place_at(self,obj,station,offset,yaw=0.):
        if not self.configured:return super().place_at(obj,station,offset,yaw)
        return WorkspaceWorld.place_at(self,obj,station,offset,yaw)

    def place_item(self,key,station):
        if not self.configured:return super().place_item(key,station)
        physical='new_desk'if station=='cable_storage'else station
        yaw=0. if physical=='old_desk'else math.pi
        p=self.place_at(self.items[key],physical,self.anchors[physical][key],yaw)
        self.last_placed[key]=p.copy();return p

    def destination(self,key):
        if not self.configured:return super().destination(key)
        p=self.centers['new_desk'].copy();p[0]+=self.anchors['new_desk'][key][0];p[2]+=self.anchors['new_desk'][key][1];p[1]=self.tops['new_desk']
        return p

    def route(self,uid,target):
        if not self.configured:return super().route(uid,target)
        p=self.np.asarray(target,dtype=float);station=min(self.centers,key=lambda k:float(self.np.linalg.norm((p-self.centers[k])[[0,2]])))
        side=1. if station=='old_desk'else -1.
        # Human work approaches beside the physical chair, then actually sits.
        work=self.jobs.get(1,{}) if hasattr(self,'jobs')else{}
        is_work=uid==1 and work.get('type')=='work_transition'
        if is_work or uid==1 and not getattr(self,'transition_enabled',False):
            # Chair half-width .3341 + declared navmesh radius .25 + .10m
            # side clearance. The old .55 stood inside the inflated chair.
            seat=self.seats[station];desired=self.np.asarray([seat[0]+.685,.18,seat[2]])
        else:
            c=self.centers[station]
            if uid==0:
                desired=self.np.asarray([c[0]+(1.0 if p[0]>=c[0]else-1.0),.18,p[2]])
            elif station=='new_desk':
                # The actual rear (+Z) point was behind the kitchen boundary.
                # Use the measured navigable short side, away from the chair.
                desired=self.np.asarray([c[0]+(1.0 if p[0]>=c[0]else-1.0),.18,p[2]])
            else:
                desired=self.np.asarray([p[0],.18,c[2]-side*.625])
        actual=self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(desired)),dtype=float)
        err=float(self.np.linalg.norm((actual-desired)[[0,2]]))
        self.event('seated_route',actor='human'if uid else'robot',station=station,declared=desired.tolist(),actual=actual.tolist(),snap_error_m=err)
        if not self.np.isfinite(actual).all()or err>.04:raise RuntimeError('Declared chair/transport approach blocked; no search')
        path=self.hs.ShortestPath();path.requested_start=self.sim.pathfinder.snap_point(self.actor(uid).base_pos);path.requested_end=self.mn.Vector3(actual)
        if not self.sim.pathfinder.find_path(path):raise RuntimeError('No native route to declared seated layout')
        return [self.np.asarray(x,dtype=float)for x in path.points][1:]or[actual]

    def focus(self,kind,hypothetical=False):
        if not self.configured:return super().focus(kind,hypothetical)
        item=WORK_ITEM[kind];p=self.np.asarray(self.items[item].translation,dtype=float).copy()
        p[1]=self.tops['old_desk'if kind=='save_session'else'new_desk']+.025
        return p

    def _endpoint_once(self,kind,clock):
        clock.check('seated_endpoint_before');self.make_pose(kind);clock.check('seated_endpoint_after')

    def make_pose(self,kind,hypothetical=False):
        from .native_family_pose import set_seated_pose,_joint_groups,_solve_fk,_world_transform
        from .workspace_pose import _quaternion_increment
        from .native_family_livingroom_visual import facial_axis_from_urdf
        np=self.np;station='old_desk'if kind=='save_session'else'new_desk';center=self.focus(kind)
        sign=1. if station=='new_desk'else -1.
        if kind=='connect_dock':
            # The inner/front laptop edge is next to the dock, not the far
            # outer screen corner. Both targets lie on actual device geometry.
            targets=[center+np.asarray([-.10,0.,-.08]),np.asarray(self.items['usb_dock'].translation)+[0.,.03,0.]]
        else:targets=[center+np.asarray([.09*sign,0.,0.]),center+np.asarray([-.09*sign,0.,0.])]
        pose=set_seated_pose(self.env,1,self.seats[station],self.centers[station]+[0.,.8,0.],hand_targets=targets,
            facing_yaw=-math.pi/2 if station=='new_desk'else math.pi/2,floor_y=.001,urdf_path=self.runtime['humanoid_urdf'])
        # Explicit shared-spine bilateral refinement supports a desk, whose two
        # targets differ from the family table. Seat/legs/root are held fixed.
        groups=_joint_groups(pose.human,[pose.names['spine1'],pose.names['spine2'],pose.names['spine3']])
        from .native_family_pose import _arm_groups
        groups+=_arm_groups(pose.human,pose.names,'left')+_arm_groups(pose.human,pose.names,'right')
        _solve_fk(pose,groups,lambda:np.concatenate([np.asarray(pose.human.ee_transform(i).translation)for i in(0,1)]),np.concatenate(targets),iterations=80,tolerance=.012)
        gaze=np.asarray(self.context['monitor'].translation)+[0.,.25,0.]if kind=='resume_work'else center+[0.,.12,0.]
        axis=np.asarray(facial_axis_from_urdf(self.runtime['humanoid_urdf'])['local_face_forward'])
        def face_direction():return np.asarray(_world_transform(pose.human.sim_obj.get_link_scene_node(pose.names['head'])))[:3,:3]@axis
        head=np.asarray(_world_transform(pose.human.sim_obj.get_link_scene_node(pose.names['head'])))[:3,3]
        direction=gaze-head;direction/=np.linalg.norm(direction)
        head_groups=_joint_groups(pose.human,[pose.names['neck'],pose.names['head']])
        _solve_fk(pose,head_groups,face_direction,direction,iterations=40,tolerance=.03)
        pose.method='seated_native_bilateral_work_FK';self.pose=pose;self.work_targets=targets
        a=list(pose.joints);b=list(a);self.work_motion_links=[]
        for link in pose.human.sim_obj.get_link_ids():
            name=pose.human.sim_obj.get_link_name(link).lower()
            if int(pose.human.sim_obj.get_link_num_joint_pos(link))==4 and ('wrist'in name or 'index1'in name or 'middle1'in name):
                start=int(pose.human.sim_obj.get_link_joint_pos_offset(link));b[start:start+4]=_quaternion_increment(a[start:start+4],0,.08).tolist();self.work_motion_links.append(int(link))
        self.work_motion=(a,b)
        audit=pose.audit();self.validate_work_endpoint(kind)
        self.pose_records.append(dict(kind=kind,tick=self.tick,seated_audit=audit,gaze_cosine=float(face_direction()@direction),gaze_target=gaze.tolist(),contact_validated=False))

    def validate_work_endpoint(self,kind):
        if self.pose is None:raise RuntimeError('No actual seated pose')
        audit=self.pose.audit()
        key=WORK_ITEM[kind];obj=self.items[key];station='old_desk'if kind=='save_session'else'new_desk'
        toward=self.seats[station]-self.np.asarray(obj.translation);toward[1]=0.;toward/=self.np.linalg.norm(toward)
        front=self.np.asarray(obj.rotation.transform_vector(self.mn.Vector3(0,0,1)))
        up=self.np.asarray(obj.rotation.transform_vector(self.mn.Vector3(0,1,0)))
        self.write('seated_pose_gate_last.json',dict(kind=kind,tick=self.tick,pose=audit,device_front_cosine=float(front@toward),device_up_cosine=float(up[1])))
        if not audit['packing_work_pose_fit']or max(self.hand_distances())>.08:raise RuntimeError('Native seated legs/seat/feet/hand gate failed')
        if float(front@toward)<.6 or up[1]<.95:raise RuntimeError('Device not upright/facing its seated user')
        if kind=='resume_work':
            if self.observation()['supports']['keyboard']!='new_desk':raise RuntimeError('Typing needs the real external keyboard')

    def move_along(self,uid,points):
        if uid==0:return WorkspaceWorld.move_along(self,uid,points)
        dt=self.dt
        try:
            # Same .11m mocap command/path at the profile's native sample rate.
            # Not a sped-up movie or a skipped native motion interval.
            self.dt=.1
            return super().move_along(uid,points)
        finally:self.dt=dt

    def face_target(self,uid,target):
        job=self.jobs.get(uid,{})
        if self.configured and job.get('type')=='transport'and job.get('phase')=='align_release'and job['key']!='usb_cable':
            # Orient the still-held device through a real bounded actor turn,
            # before the original FK lowering/release. Never reset a placed
            # object or silently accept a reversed keyboard/laptop.
            obj=self.items[job['key']]
            front=self.np.asarray(obj.rotation.transform_vector(self.mn.Vector3(0,0,1)))
            yaw=math.atan2(float(front[0]),float(front[2]));error=(math.pi-yaw+math.pi)%(2*math.pi)-math.pi
            if abs(error)<=.015:return True
            if uid==1:
                from .workspace_facing_v9 import logical_heading
                heading=logical_heading(native_state(self))
            else:heading=float(self.actor(uid).base_rot)
            desired=heading+error;target=self.np.asarray(self.actor(uid).base_pos)+[math.cos(desired),0.,-math.sin(desired)]
        return super().face_target(uid,target)

    def _schedule_robot(self):
        if 0 in self.jobs or self.robot_pending is not None:return
        options=self.flow.help_set(self.observation())
        # One valid reference allocation, not a public action mask or uniqueGT.
        order={'usb_dock':0,'keyboard':1,'mouse':2,'usb_cable':3,'laptop':4}
        options.sort(key=lambda a:order.get(a[1],9)if len(a)>1 else 9)
        for candidate in options:
            if candidate==('WAIT',):break
            try:self.start_transport(0,candidate[1]);break
            except RuntimeError as error:
                if not str(error).startswith('BUSY:'):raise

    def schedule(self):
        if self.seated_finished:
            # Primary private preference: continue the resumed work while the
            # partner finishes cleanup. This is visible ongoing seated typing.
            self.apply_work_motion();self._schedule_robot();return
        return super().schedule()

    def advance_job(self,uid,job):
        if job.get('phase')=='SEATED_HOLD_BARRIER':return False
        if job['type']=='transport'and job['phase']in('reach_release','retract'):
            from .workspace_seated_transport_v4 import withdraw_after_release
            self.flow.validate(self.observation());self.interactions.check_transport(uid,job['key'],int(self.items[job['key']].object_id),self.jobs)
            return withdraw_after_release(self,uid,job)
        done=super().advance_job(uid,job)
        if job['type']=='transport'and job.get('phase')in('reach_grasp','reach_release')and job['reach']['index']==0:
            from .workspace_seated_transport_v4 import retime_reach
            retime_reach(self,uid,job['reach'])
        return done

    def after_interval(self,elapsed):
        job=self.jobs.get(1)
        if job and job.get('phase')=='SEATED_HOLD_BARRIER':
            self.validate_work_endpoint('resume_work');self.flow.advance(elapsed,self.observation())
            self.interactions.release(job['key'],self.jobs,True);self.seated_finished=True
            self.event('seated_resume_hold_ACK',actual_native_interval=True,standing_exit=False)
            # The already committed work measurement is retained as evidence.
            self.work_actual_motion=None
            return
        super().after_interval(elapsed)
        job=self.jobs.get(1)
        if job and job.get('phase')=='WORK'and job['work_kind']not in self.captured_work_samples:
            self.captured_work_samples.add(job['work_kind'])
            self.render('work_'+job['work_kind'],record=False,export_sample=True)
        if job and job.get('work_kind')=='resume_work'and job.get('phase')=='EXIT_PLAN':
            job['phase']='SEATED_HOLD_BARRIER';self.interactions.items[job['key']]['phase']='SEATED_HOLD_BARRIER'

    def current_action(self,uid):
        if uid==1 and self.seated_finished:return 'SEATED working at keyboard'
        return super().current_action(uid)

    def runtime_terminal(self):
        if not self.seated_finished:return False
        self.validate_work_endpoint('resume_work')
        return bool(self.flow.complete(self.observation())and not self.jobs and not self.interactions.items
            and not self.interactions.pending and self.transition is None and self.robot_pending is None)

    def update_held(self, uid, key, job):
        from .workspace_transport import held_update
        return held_update(self, uid, key, job)

    def render(self,snapshot=None,record=True,final_hold=False,export_sample=False):
        from .family_visualization import make_model_inputs,caption_bird_identities
        views=self.capture_now();obs=self.observation()
        current=dict(tick=self.tick,native_time_seconds=float(self.sim.get_world_time()),frame_id=self.frames,ack_id=len(self.events),
            robot_action=self.current_action(0),human_action=self.current_action(1),captions=[],current_objects=[],final_hold=final_hold)
        if export_sample:
            directory=self.out/'model_input_samples'/snapshot;directory.mkdir(parents=True,exist_ok=False)
            packet=make_model_inputs(views,current);rows=[]
            for name in('bird','human','robot'):
                image=packet['views'][name]
                if name=='bird':image,_=caption_bird_identities(views,object_ids=self.PUBLIC_IDS)
                p=directory/(name+'.png');image.save(p);rows.append(dict(view=name,path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            protocol=json.loads((self.repo/self.PROTOCOL).read_text(encoding='utf-8'));(directory/'prompt.txt').write_text(protocol['neutral_prompt'],encoding='utf-8')
            self.write(str(directory.relative_to(self.out)/'metadata.json'),dict(current,model_images=rows,cameras=views['cameras'],private_policy_supplied=False,viewer_progress_supplied=False))
        viewer=dict(current);viewer['captions']=['Save existing work; share device delivery; sit and resume; clear the old table.',
            'Seated FK and native motion; semantic dock/typing, no OS or contact-force simulation.',
            'VIEWER ONLY: '+str(len(self.flow.completed_work))+'/'+str(self.WORK_COUNT)+' work ACKs; cable '+str(obs['supports']['usb_cable'])]
        image=self.compose(views,viewer,dict(both_hands_free=obs['both_hands_free']),size=(1600,1200),font_path=self.font,title=self.VIEWER_TITLE,mode='scripted_reference')
        if record:
            raw=[]
            if not final_hold:
                directory=self.out/'raw_frames'/('%06d'%self.frames);directory.mkdir(parents=True,exist_ok=False)
                for name in('bird','human','robot'):
                    p=directory/(name+'.png');views['frames'][name].save(p,compress_level=1);raw.append(dict(view=name,path=p.relative_to(self.out).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
                self.last_raw_rows=raw
            else:raw=self.last_raw_rows
            if self.writer:self.writer.append_data(self.np.asarray(image))
            self.metadata.write(json.dumps(dict(current,cameras=views['cameras'],raw_images=raw,model_input=False))+'\n');self.metadata.flush();self.frames+=1
        if snapshot:image.save(self.out/'snapshots'/(snapshot+'.png'))
        return image

    def run(self):
        import imageio.v2 as imageio
        self.writer=imageio.get_writer(str(self.out/'workspace_reference.mp4'),fps=round(1/self.dt),codec='libx264',quality=7,macro_block_size=1)
        self.render('initial',export_sample=True);self._last_captured_tick=self.tick
        try:self._run_intervals()
        except BaseException as error:
            self.error=repr(error)
            if self.tick>self._last_captured_tick:self.render('failure_actual_current')
            raise
        self.render('final',record=False,export_sample=True)
        for _ in range(20):self.render(final_hold=True)

    def close(self,setup_only=False):
        super().close(setup_only)
        p=self.out/'result.json'
        if p.exists():
            row=json.loads(p.read_text(encoding='utf-8'));row.update(runtime_version=self.VERSION,model_calls=0,work_count=self.WORK_COUNT,seated_work=True,native_ready=False)
            self.write('result.json',row)

    def _plan(self, job, entry):
        self._planning_active = True
        self._planning_transaction = getattr(self, '_planning_transaction', 0)+1
        self._plan_event(dict(stage='PLAN_START', direction='ENTRY' if entry else 'EXIT'))
        clock = PlanningClock(self._plan_event)
        self._planning_started = clock.started
        clock.check('snapshot_inventory_before')
        # Keep the original exact snapshot class and all identity/matrix gates.
        # A pybind wrapper lifetime is a hypothesis, not a native-owner proof.
        pin_nodes = sensor_nodes(self)
        pin_before = {name: id(node) for name, node in pin_nodes.items()}
        snapshot = PlanningSnapshot(self)
        snapshot._sensor_node_keepalive = pin_nodes
        self.planning_records.append(dict(sensor_wrapper_keepalive_before=pin_before,
            snapshot_sensor_ids=dict(snapshot.sensor_ids), wrapper_lifetime_hypothesis=True))
        clock.check('snapshot_inventory_after')
        original_error = None; path = None; payload = None
        try:
            clock.check('before_endpoint_or_exit_capture')
            if entry:
                self._endpoint_once(job['work_kind'], clock)
                payload = dict(pose=self.pose, work_targets=self.work_targets, work_motion=self.work_motion,
                               work_motion_links=self.work_motion_links)
                goal = native_state(self)
            else:
                goal = job['entry_snapshot'].native
            path = seated_path(snapshot.native, goal, snapshot.native['groups'],self.profile['timing']['sit_stand_min_intervals'])
            measurements = []; previous = snapshot.native
            for state in path['states']:
                measured = self._apply_state(state, clock)
                if measured['native_time'] != snapshot.native['native_time']:
                    raise RuntimeError('Hypothetical FK path advanced native time')
                measurements.append(dict(index=state['index'], alpha=state['alpha'], barrier=state['barrier'],
                    native=measured, deltas=check_interval(previous, measured, snapshot.native['groups'])))
                previous = measured
            path['measured_hypothetical_states'] = measurements
            clock.check('path_validated')
        except BaseException as failure:
            original_error = failure
            try: failed = native_state(self)
            except Exception as read_error: failed = dict(read_error=repr(read_error))
            try:
                self.write('transition_failed_planning_before_restore.json', dict(error=repr(failure), current=failed,
                           lease=deepcopy(self.interactions.items), phase=job['phase']))
            except Exception as logging_error:
                self.planning_records.append(dict(primary_failure=repr(failure), failure_record_write_error=repr(logging_error)))
        finally:
            restore_error = None
            try: restored = snapshot.restore(clock)
            except BaseException as failure:
                restore_error = failure; restored = dict(error=repr(failure))
            try: pin_after = {name: id(node) for name, node in sensor_nodes(self).items()}
            except Exception as pin_read_error: pin_after = dict(read_error=repr(pin_read_error))
            row = dict(sensor_wrapper_keepalive=dict(before=pin_before, after=pin_after,
                           snapshot_ids=dict(snapshot.sensor_ids), wrapper_lifetime_hypothesis=True,
                           native_owner_change_allowed=False),
                       direction='ENTRY' if entry else 'EXIT', error=repr(original_error) if original_error else None,
                       restore_error=repr(restore_error) if restore_error else None,
                       restoration=restored, planning_timed_out=clock.timed_out, path=path)
            self.transition_records.append(row)
            logging_error = None
            try: self.write('transition_planning_records.json', self.transition_records)
            except Exception as failure: logging_error = failure
            self._planning_active = False
            try: self._plan_event(dict(stage='PLAN_FAILED' if original_error or restore_error else 'PLAN_DONE',
                                       restoration_passed=restore_error is None))
            except Exception as failure:
                if logging_error is None: logging_error = failure
            if restore_error is not None:
                if original_error is not None: raise original_error from restore_error
                raise restore_error
            if logging_error is not None and original_error is None: raise logging_error
        if original_error is not None: raise original_error
        if clock.timed_out: raise TimeoutError('Timed-out planning cannot produce work ACK')
        if entry:
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=path['N'],
                              work_seconds=self.flow.durations[job['work_kind']], reserve_exit=True)
            job['entry_snapshot'] = snapshot
            for key, value in payload.items(): setattr(self, key, value)
        else:
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=path['N'])
        # Paired-frame alpha0 application must preserve the already visible
        # restored F/q/anchor. It does not consume or skip an actual interval.
        alpha0 = self._apply_state(path['states'][0])
        check_interval(snapshot.native, alpha0, snapshot.native['groups'])
        self.transition = dict(path=path, index=0, direction='ENTRY' if entry else 'EXIT')
        job['phase'] = 'ENTER' if entry else 'EXIT'
        self.interactions.items[job['key']]['phase'] = job['phase']

    def _run_intervals(self):
        from .workspace_transport import held_update
        while not self.runtime_terminal():
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=1)
            before = float(self.sim.get_world_time())
            self.schedule()
            for uid, job in list(self.jobs.items()):
                require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=1)
                if self.advance_job(uid, job): del self.jobs[uid]
                if float(self.sim.get_world_time()) != before: raise RuntimeError('Command-side clock advance before native interval')
            idle = [uid for uid in (0, 1) if uid not in self.jobs and not (uid == 1 and (self.seated_finished or self.interactions.human_busy(self.jobs, self.flow, self.transition)))]
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=1)
            elapsed = self.step_native(before)
            interval = dict(kind='ACTUAL_INTERVAL', tick=self.tick, elapsed_native=elapsed,
                status='POST_STEP_VALIDATION_PENDING', phase=self.jobs.get(1, {}).get('phase'),
                lease=deepcopy(self.interactions.items))
            self.transition_records.append(interval)
            for uid, job in self.jobs.items():
                if job.get('held'):
                    self.interactions.check_transport(uid, job['key'], int(self.items[job['key']].object_id), self.jobs)
                    self.update_held(uid, job['key'], job)
            current = native_state(self)
            interval['current'] = current
            if self.transition is not None:
                expected = self.transition['path']['measured_hypothetical_states'][self.transition['index']]['native']
                for key in ('F', 'q', 'hands', 'feet'):
                    if key in ('hands', 'feet'):
                        if set(current[key]) != set(expected[key]) or any(
                                self.np.max(self.np.abs(self.np.asarray(current[key][i])-expected[key][i])) > TOL for i in current[key]):
                            raise RuntimeError('Post-step path FK readback differed: '+key)
                    elif self.np.max(self.np.abs(self.np.asarray(current[key])-expected[key])) > TOL:
                        raise RuntimeError('Post-step fixed path state differed: '+key)
            delta = check_interval(self.previous_human, current, current['groups'])
            interval.update(status='CONTINUITY_VALID', deltas=delta, first_subsequent_gait_checked=True)
            self.previous_human = current
            self.after_interval(elapsed)
            for uid in idle: self.event('observed_WAIT', actor='human' if uid else 'robot', native_ticks=1,
                interval_seconds=elapsed, reason='No accepted native job/transition/lease throughout this interval')
            self.render()
            self._last_captured_tick = self.tick
            # Append each measured interval once. Rewriting the complete growing
            # history every tick is quadratic telemetry work, not simulation.
            with (self.out/'transition_actual_intervals.jsonl').open('a',encoding='utf-8') as ledger:
                ledger.write(json.dumps(interval,ensure_ascii=False,allow_nan=False)+'\n')
            self.write('progress.json', dict(tick=self.tick, native_time_seconds=float(self.sim.get_world_time()),
                state=self.flow.snapshot(), human_phase=self.jobs.get(1, {}).get('phase'),
                robot_action=self.current_action(0), human_action=self.current_action(1)))
