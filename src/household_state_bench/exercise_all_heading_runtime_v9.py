"""Same human heading/ground targets through one intended-rigid SDK binding.

Task layout, phases, routing, gait, FK targets and all numeric gates remain.
The original SDK initialization is retained; per-interval human yaw callsites
and the six-pose setup use the existing v6 full rigid command. No measured
matrix projection or native anatomy resizing is introduced.
"""
import json
import math
from .exercise_heading_binding_v6 import ExerciseHeadingWorldV6,ExerciseHeadingRuntimeV6
from .exercise_reference_v2 import WORK_ITEM,PREREQUISITE_FRAMES,rigid_inverse,sha
from .exercise_recording_v2 import ExerciseRecorderV2

class ExerciseAllHeadingWorldV9(ExerciseHeadingWorldV6):
    def command_human_heading(self,yaw,ground,callsite):
        self._human_heading_callsite=callsite
        try:return self.command_supply_heading(yaw,ground)
        finally:self._human_heading_callsite=None

    def command_supply_heading(self,yaw,ground):
        callsite=getattr(self,'_human_heading_callsite',None)or'supply_facing'
        row=dict(tick=self.tick,native_seconds=float(self.sim.get_world_time()),callsite=callsite,
            intended_yaw=float(yaw),intended_ground=[float(v)for v in ground],
            before_ground=list(self.actor(1).base_pos),existing_v6_rigid_command_reused=True)
        self.write('human_heading_callsite_inflight.json',row)
        super().command_supply_heading(yaw,ground)
        row['after_ground']=list(self.actor(1).base_pos)
        with(self.out/'human_rigid_heading_callsites.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')

class ExerciseAllHeadingRuntimeV9(ExerciseHeadingRuntimeV6):
    heading_probe=False
    def move(self, uid, points):
        if uid==0:return super().move(uid,points)
        w,np=self.w,self.w.np;a=w.actor(uid)
        before=np.asarray(a.base_pos,dtype=float); position=before.copy()
        if uid==0:position[1]+=w.robot_navmesh_floor_delta
        if not points:return True
        delta=points[0]-position
        heading=math.atan2(-float(delta[2]),float(delta[0])) if np.linalg.norm(delta[[0,2]])>.003 else float(a.base_rot)
        turn=(heading-float(a.base_rot)+math.pi)%(2*math.pi)-math.pi
        yaw=float(a.base_rot)+max(-.15,min(.15,turn))
        # Turn before moving; carried-bar corner sweeps include these samples.
        if abs(turn)<.18:
            distance=float(np.linalg.norm(delta));amount=min(distance,1.0*w.dt)
            if distance>1e-8:position+=delta/distance*amount
            if distance<=amount+1e-8:points.pop(0)
        physical=position-np.asarray([0.,w.robot_navmesh_floor_delta,0.]) if uid==0 else position
        w.command_human_heading(yaw,physical,'human_move')
        travelled=float(np.linalg.norm(physical-before))
        if uid==1 and travelled>1e-7:
            base=w.mn.Matrix4(a.base_transformation);w.walk.reset(w.mn.Matrix4(base))
            # reset() retains its Matrix4 argument; keep the admitted path base
            # separate from the controller's own forward translation.
            w.walk.translate_and_rotate_with_gait(travelled,0.)
            w.apply_human_motion(list(w.walk.joint_pose),w.walk.obj_transform_offset,base)
            actual_ground=np.asarray(a.base_pos,dtype=float)
            self.require(np.linalg.norm(actual_ground-physical)<=2e-5,'Human gait changed the admitted path position')
        self.event('native_locomotion_sample',actor='human' if uid else 'robot',position=physical.tolist(),
                   native_distance_m=travelled,yaw=yaw,gait_applied=uid==1 and travelled>1e-7)
        actual_step=float(np.linalg.norm(np.asarray(a.base_pos)-before))
        self.require(actual_step<=1.0*w.dt+2e-5,'Existing base walking step-speed bound exceeded')
        return not points


    def begin_set(self):
        w=self.w;w.command_human_heading(float(w.layout['human_lift']['yaw']),w.layout['human_lift']['position'],'begin_set');w.stand()
        self.retarget=self.make_retarget();support=w.supported('barbell','lift_zone')
        self.require(support['verified'],'Bar support lost before actual exercise')
        self.flow.begin_deadlift(dict(actor='human',object_id='barbell',supported=True,
            work_pose_verified=True,authored_mapping_consistent=w.frames['barbell']['operational_mapping_verified']))
        self.motion_start=float(w.sim.get_world_time());self.human_job={'kind':'DeadliftSet','previous_source_index':None};self.human_state='deadlift'
        self.sample_name='deadlift_start'


    def advance_work_approach(self):
        w=self.w;job=self.human_job
        if self.human_state=='approach_work':
            if not self.move(1,job['route']):return
            w.stand();self.human_state='face_work'
        actor=w.actor(1);yaw=float(actor.base_rot);target=job['target']
        turn=(float(target['yaw'])-yaw+math.pi)%(2*math.pi)-math.pi
        if abs(turn)>.015:
            w.command_human_heading(yaw+max(-.15,min(.15,turn)),target['position'],'work_station_face');w.stand()
            self.event('human_face_work_station',remaining_yaw=turn,actual_position=list(actor.base_pos))
            return
        kind=job['selected_work'];key=WORK_ITEM[kind];obj=self.flow.private_audit()['objects'][key]
        if obj['claim']is not None or obj['held_by']is not None or obj['zone']!='next_station':
            self.event('work_prop_changed_during_observed_approach',object_id=key)
            self.human_job=None;self.human_state='next';return
        self.begin_work(kind)


    def prerequisites(self):
        """Six declared zero-time native anatomy samples; NEVER a completed set."""
        w=self.w;actor=w.actor(1)
        original=(list(actor.sim_obj.joint_positions),w.mn.Matrix4(actor.offset_transform),w.mn.Matrix4(actor.base_transformation))
        bar=w.mn.Matrix4(w.items['barbell'].transformation);before=float(w.sim.get_world_time())
        try:
            row=w.layout['human_lift'];w.command_human_heading(float(row['yaw']),row['position'],'six_pose_prerequisite');w.stand()
            self.retarget=self.make_retarget()
            initial_expected=w.np.asarray(w.layout['scene_transform_rows'])@self.timeline.bar[0]@rigid_inverse(w.frames['barbell']['body_from_mesh_rows'])
            self.require(w.np.max(w.np.abs(w.np.asarray(w.matrix_rows(bar))-initial_expected))<=.01,
                         'Declared initial bar body pose differs from measured mesh/COM authored frame')
            initial_support=w.supported('barbell','lift_zone')
            self.require(initial_support['verified'],'Original bar is not supported at declared exercise floor')
            initial_supports={key:w.supported(key,zone)for key,zone in
                              (('barbell','lift_zone'),('yoga_block','equipment_storage'),
                               ('hand_towel','linen_home'),('yoga_mat','next_station'))}
            self.require(all(r['verified']for r in initial_supports.values()),'One of four exact initial props lacks declared native support')
            for index in PREREQUISITE_FRAMES:
                self.apply_bar(index);audit=self.retarget.fit(index,strict=False)
                self.prerequisite_rows.append(audit)
                w.write('prerequisite_samples.json',self.prerequisite_rows)
                capture=w.capture_now(w.items['barbell'].translation)
                for name,img in capture['frames'].items():
                    target=w.out/'prerequisite_frames';target.mkdir(exist_ok=True);img.save(target/('%03d_%s.png'%(index,name)))
                self.require(audit['native_pose_verified'],'Authored exercise prerequisite failed frame '+str(index))
            self.require(abs(float(w.sim.get_world_time())-before)<1e-8,
                         'A zero-time six-pose prerequisite unexpectedly advanced native world time')
            report={'status':'EXERCISE_SIX_POSE_PREREQUISITES_OBSERVED','scope':'Env initialization and six static native FK samples only',
                    'frames':self.prerequisite_rows,'native_retarget_metadata':self.retarget.native_metadata,'actual_template_frames':w.frames,'initial_bar_support':initial_support,
                    'initial_object_supports':initial_supports,'source_freeze_sha256':sha(w.out/'source_freeze.json'),
                    'native_world_before':before,'native_world_after':float(w.sim.get_world_time()),
                    'layout_sha256':sha(w.out/'layout.frozen.json'),'asset_manifest_sha256':sha(w.repo/'assets/home_exercise_v1.json'),
                    'motion_sha256':self.timeline_sha(),
                    'task_work_completed':False,'actual_transport_grasp_release_or_swept_carry':'PENDING_FULL_REFERENCE',
                    'native_ready':False,'continuous_motion_or_reference_video_validated':False}
            from .exercise_execution import source_files,digest
            report['source_sha256']={path.relative_to(w.repo).as_posix():digest(path)
                                    for path in source_files(w.repo)if path.suffix=='.py'}
            report['external_native_inputs']={key:digest(w.runtime[key])for key in ('humanoid_urdf','humanoid_motion','dataset')}
            w.write('prerequisite_report.json',report)
            return report
        finally:
            if self.retarget is not None:self.retarget.restore()
            actor.set_joint_transform(*original);actor.update();w.items['barbell'].transformation=bar
            self.retarget=None


    def start_robot(self):
        if not self.heading_probe:return super().start_robot()
        if self.w.tick<self.next_decision_tick:return
        commands=('hand_towel','yoga_block');index=getattr(self,'heading_probe_supply_index',0)
        if index>=len(commands):
            self.next_decision_tick=self.w.tick+10
            self.event('heading_probe_literal_wait',command='WAIT',model_request=False);return
        key=commands[index];source=self.flow.private_audit()['objects'][key]['zone']
        target=self.flow.claim_transport('robot','SUPPLY_ITEM',key)
        self.robot_job=dict(action='SUPPLY_ITEM',key=key,source=source,target=target,phase='approach',
            route=self.route(0,self.w.layout['robot_approaches'][source]),route_verified=True)
        self.heading_probe_supply_index=index+1
        self.event('robot_action_attempt',action='SUPPLY_ITEM',object_id=key,source=source,target=target,
            scripted_coverage_choice=True,model_request=False)

    def run_workstation_heading_probe(self,max_ticks=600):
        w=self.w;self.heading_probe=True;self.coverage_probe=False
        w.write('heading_probe_contract.json',dict(original_evaluation_init=True,
            robot_script=['SUPPLY_ITEM hand_towel','SUPPLY_ITEM yoga_block','WAIT'],
            human_policy_unchanged=True,model_calls=0,max_control_ticks=max_ticks,
            no_actor_pose_override=True,stop='Actual towel work then block work completed/released; cleanup not attempted'))
        self.recorder=ExerciseRecorderV2(w,self.protocol);error=None
        try:
            self.record('initial')
            for _ in range(max_ticks):
                w.step();self.flow.advance_clock(float(w.sim.get_world_time()))
                self.advance_robot();self.advance_human();self.record(self.sample_name);self.sample_name=None
                if 'BlockStretch'in self.flow.private_audit()['completed']:break
            audit=self.flow.private_audit();work=[r['work']for r in w.events if r['event']=='human_work_completed']
            self.require(work==['TowelWipe','BlockStretch'],'Declared towel-first then block work coverage not established')
            self.require(self.human_job is None and self.robot_job is None and w.hands_empty(),
                'Heading boundary probe left actor work or native grasp pending')
            self.require(all(o['claim']is None and o['held_by']is None for o in audit['objects'].values()),
                'Heading boundary probe left ownership pending')
            self.require(all(r['native_pose_verified']for r in self.motion_rows+self.work_rows),
                'Original strict motion/hand/feet/sole gate failed')
            supports={k:w.supported(k,'lift_zone'if k=='barbell'else'next_station')for k in('barbell','yoga_block','hand_towel')}
            self.require(all(v['verified']for v in supports.values()),'Work completion lacks current released support')
            return dict(status='HUMAN_ALL_HEADING_PREREQUISITE_PASS',model_calls=0,full_task=False,
                human_completed=audit['completed'],work_order=work,both_hands_empty=True,current_supports=supports,
                actual_bar_samples=len(self.motion_rows),actual_work_samples=len(self.work_rows),
                native_tick=w.tick,native_seconds=float(w.sim.get_world_time()),equipment_cleanup_not_attempted=True)
        except BaseException as exc:
            error=repr(exc)
            if self.recorder.previous_tick!=w.tick:
                try:self.record('heading_probe_error')
                except Exception as capture:w.write('failure_capture_error.json',dict(error=repr(capture)))
            raise
        finally:
            self.recorder.close()
            for name,rows in [('actual_events.json',w.events),('private_workflow_audit.json',self.flow.private_audit()),
                ('exercise_motion_samples.json',self.motion_rows),('next_work_motion_samples.json',self.work_rows),
                ('native_routes.json',self.route_rows),('native_clock_samples.json',w.native_clock_samples)]:w.write(name,rows)
            w.write('heading_probe_stop.json',dict(error=error,human_state=self.human_state,
                human_job=None if self.human_job is None else{k:self.human_job.get(k)for k in('kind','phase','selected_work')},
                both_hands_empty=w.hands_empty(),full_task=False,model_calls=0))
