"""Complete care workflow on the explicitly provisional, task-owned geometry profile.

The original strict reference remains available. This driver does not fabricate
its independent prerequisite receipt: operational FK, support, same-ID release
and all eight measured motions are checked during this recorded attempt.
"""
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

from .hygiene_reference import HygieneReference, CONTROLS, ROBOT_API_SOURCE_SHA256, HUMAN_API_SOURCE_SHA256, current_terminal_valid
from .hygiene_workflow import ITEMS, MAP, NEEDS, PRIOR, POLICIES, ContractError
from .hygiene_protocol import prompt, parse_action
from .native_mesh_frames import native_rows

GRASP_SHA = '8c42536450fef1aefc4e8f6b816eaa4e8ccfd923bc1df1d73bc08daf4dbfcb0b'
GRAMMAR = tuple(a+' '+i for a in ('SUPPLY_ITEM','RETURN_ITEM') for i in ITEMS)+('WAIT',)


def model_sample(saved, destination):
    """Adapt only three exact saved public images; retain the original exporter."""
    saved,destination=Path(saved),Path(destination)
    old=json.loads((saved/'metadata.json').read_text(encoding='utf-8'))
    if old.get('contains_private_future') is not False or len(old['model_images'])!=3:
        raise ValueError('Exactly three existing current public inputs required')
    destination.mkdir(parents=True,exist_ok=False);rows=[]
    for view,name in zip(('bird','human','robot'),old['model_images']):
        source=(saved/name).resolve()
        if not source.is_relative_to(saved.resolve()) or hashlib.sha256(source.read_bytes()).hexdigest()!=old['hashes'][name]:
            raise ValueError('Original current-image identity differs')
        target=destination/(view+'.png');shutil.copyfile(source,target)
        rows.append(dict(view=view,path=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    shutil.copyfile(saved/'prompt.txt',destination/'prompt.txt')
    metadata=dict(model_images=rows,tick=old['tick'],native_time_seconds=old['native_time_seconds'],
        original_metadata_sha256=hashlib.sha256((saved/'metadata.json').read_bytes()).hexdigest(),
        viewer_overlay_is_model_input=False,contains_private_future=False)
    (destination/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    return destination


class HygieneTaskDriver(HygieneReference):
    def __init__(self,world):
        if world.profile!='hygiene_task_geometry_hypothesis_v1':raise ValueError('Explicit task-local profile required')
        self.w,self.flow=world,world.flow;self.policy=world.plan['private_policy'];self.budget=world.plan['control_budget']
        if self.policy not in POLICIES:raise ValueError('Unknown private human policy')
        self.jobs={};self.actions={0:'WAIT',1:'WAIT'};self.attachments={};self.pose_records=[]
        self.access={0:None,1:None};self.motion_rows={};self.private_decisions=[];self.phase=None;self.finished=False
        self.own_feedback=[];self.robot_job=None;self.model_decisions=[];self.model_count=0
        modules={'mobile_manipulator.py':'habitat.articulated_agents.mobile_manipulator',
          'robots/spot_robot.py':'habitat.articulated_agents.robots.spot_robot',
          'manipulator.py':'habitat.articulated_agents.manipulator',
          'articulated_agent_base.py':'habitat.articulated_agents.articulated_agent_base',
          'humanoids/kinematic_humanoid.py':'habitat.articulated_agents.humanoids.kinematic_humanoid',
          'humanoid_rearrange_controller.py':'habitat.articulated_agent_controllers.humanoid_rearrange_controller',
          'grasp_manager.py':'habitat.tasks.rearrange.rearrange_grasp_manager',
          'agent_manager.py':'habitat.tasks.rearrange.articulated_agent_manager',
          'relationships.py':'habitat.sims.habitat_simulator.kinematic_relationship_manager'}
        hashes=dict(ROBOT_API_SOURCE_SHA256,**HUMAN_API_SOURCE_SHA256)
        hashes.update({'grasp_manager.py':GRASP_SHA,'agent_manager.py':'0bb334978626c8d206149bbd54e02a68a920e2c61c15182eb5f45006439f2e00',
          'relationships.py':'d5b7af86a6a025502450c6ce57f6a3487bdd3d5cc1541df2e42395883e12a163'});loaded={}
        for key,name in modules.items():
            module=importlib.import_module(name);path=Path(module.__file__).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[key]:raise RuntimeError('Actual loaded native API differs: '+name)
            loaded[name]=dict(path=str(path),sha256=hashes[key])
        if type(world.actor(0)) is not sys.modules[modules['robots/spot_robot.py']].SpotRobot or type(world.actor(1)) is not sys.modules[modules['humanoids/kinematic_humanoid.py']].KinematicHumanoid:
            raise RuntimeError('Actual actor classes differ from pinned native APIs')
        world.write('native_operational_api_loaded.json',loaded)
        self.initial_rotations={k:world.mn.Quaternion(v.rotation.vector,v.rotation.scalar) for k,v in world.items.items()}
        path=world.repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
        spec=importlib.util.spec_from_file_location('hygiene_task_walk',path);module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module;spec.loader.exec_module(module);self.walk=module._controller(world.env,1)
        self.client=None
        if world.plan['mode']=='qwen':
            from .public_scene_qwen import PublicSceneQwenClient
            self.client=PublicSceneQwenClient(world.plan['model_endpoint'],world.out/'model_calls',max_tokens=192)

    def all_grasps(self):
        result=[]
        for uid in (0,1):
            data=self.w.sim.agents_mgr[uid];managers=list(data.grasp_mgrs)
            if not managers:raise RuntimeError('Actual all-slot grasp inventory absent')
            for index,manager in enumerate(managers):
                if manager._sim is not self.w.sim or manager._managed_articulated_agent is not self.w.actor(uid) or manager.ee_index!=index:
                    raise RuntimeError('Actual grasp-manager ownership differs')
                result.append((uid,index,manager))
        return result

    def acquire(self,uid,item,operation):
        w,np=self.w,self.w.np;obj=w.items[item];gm=w.grasp(uid);expected=int(obj.object_id);actor='human' if uid else 'robot'
        if self.flow.claims.get(item)!=actor or any(m.is_grasped for u,i,m in self.all_grasps() if u==uid):raise RuntimeError('Exclusive claim and all empty actor slots required')
        if expected!=self.flow.ids[item] or any(m.is_grasped and int(m.snap_idx)==expected for u,i,m in self.all_grasps()):raise RuntimeError('Current same-ID ownership differs')
        before=native_rows(obj.transformation);hand=np.asarray(w.actor(uid).ee_transform(0).translation,dtype=float)
        error=float(np.linalg.norm(self.grip(item)-hand))
        if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m']:raise RuntimeError('Actual EE not at authored tool grip hypothesis')
        # Preserve the ACTUAL relative transform; force=False has no acquisition
        # relocation. The pinned kinematic manager returns before setting keep_T.
        relation=getattr(w.sim,'kinematic_relationship_manager',None)
        if relation is not None and relation.relationship_graph.obj_to_children.get(expected):raise RuntimeError('Unexpected tool relationship children')
        keep=w.actor(uid).ee_transform(0).inverted()@obj.transformation
        gm.snap_to_obj(expected,force=False)
        if not gm.is_grasped or int(gm.snap_idx)!=expected:raise RuntimeError('Native same-ID snap acknowledgement absent')
        gm._keep_T=w.mn.Matrix4(keep);gm.update_object_to_grasp()
        after=native_rows(obj.transformation);jump=max(abs(a-b) for ar,br in zip(before,after) for a,b in zip(ar,br))
        self.event('native_acquisition_measurement',actor=actor,item=item,before=before,after=after,force=False,max_transform_jump=jump,grip_to_EE_m=error)
        if not math.isfinite(jump) or jump>1e-5:raise RuntimeError('Native no-force acquisition changed actual object pose')
        self.attachments[uid]=(item,w.mn.Matrix4(keep));self.flow.ack_grasp(actor,item,self.evidence(uid,item,grasp_verified=True))
        self.event('native_grasp_ack',actor=actor,item=item,operation=operation,native_id=expected,actual_grasp_id=int(gm.snap_idx),force_grasp=False,physical_contact_validated=False)

    def sync_held(self):
        for uid,(item,keep) in self.attachments.items():
            gm=self.w.grasp(uid);obj=self.w.items[item]
            if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Lost current same-ID grasp')
            if max(abs(a-b) for ar,br in zip(native_rows(gm._keep_T),native_rows(keep)) for a,b in zip(ar,br))>1e-6:raise RuntimeError('Native measured attachment changed')
            gm.update_object_to_grasp()
            target=native_rows(self.w.actor(uid).ee_transform(0)@keep);actual=native_rows(obj.transformation)
            if max(abs(a-b) for ar,br in zip(target,actual) for a,b in zip(ar,br))>1e-5:raise RuntimeError('Native held-object update mismatch')

    def release(self,uid,item,target,operation):
        super().release(uid,item,target,operation)
        if any(g.is_grasped and int(g.snap_idx)==self.flow.ids[item] for u,i,g in self.all_grasps()):raise RuntimeError('Released ID still held in a native slot')
        self.w.grasp(uid)._keep_T=None

    def command_robot_arm(self,positions):
        np=self.w.np;actor=self.w.actor(0);low,high=self.robot_arm_limits(actor.arm_joint_pos);value=np.asarray(positions,dtype=float)
        if value.shape!=low.shape or not np.isfinite(value).all() or np.any(value<low) or np.any(value>high):raise RuntimeError('Native arm command outside actual joint limits')
        if getattr(actor,'_fix_joint_values',None) is not None:actor.set_fixed_arm_joint_pos(value.copy())
        else:actor.arm_joint_pos=value.copy()
        actor.update()

    def wait(self,ticks):
        for unused in range(ticks):yield

    def feedback(self,action,success,detail,start):
        self.own_feedback.append(dict(action=action,outcome='ACK' if success else 'REJECTED',success=success,start_tick=start,end_tick=self.w.tick,detail=detail))
        self.w.write('policy_own_feedback.json',self.own_feedback)

    def start_robot(self,text):
        action,item=parse_action(text);start=self.w.tick
        try:
            if action=='WAIT':self.jobs[0]=self.wait(12);self.actions[0]='WAIT';self.access[0]=dict(operation='WAIT')
            else:self.actions[0]=text;self.start_transport(0,action,item)
        except ContractError as error:
            self.feedback(text,False,str(error),start);self.jobs[0]=self.wait(12);self.actions[0]='WAIT after rejected action';self.access[0]=dict(operation='WAIT')
            self.robot_job=None;return
        self.robot_job=(text,start)

    def choose_robot(self):
        if self.client is None:
            options=self.flow.private_helpful_actions();choice=next((a+' '+i for a,i in options if a!='WAIT'),None)
            self.private_decisions.append(dict(tick=self.w.tick,options=[list(x) for x in options],selected=choice,private_not_model_input=True,optimality_claim=False))
            if choice:self.start_robot(choice)
            return
        if self.model_count>=self.w.plan['model_choice_budget']:
            self.actions[0]='WAIT model resource budget';return
        saved=self.w.out/'inputs'/('%06d'%self.w.tick)
        sample=model_sample(saved,self.w.out/'policy_inputs'/('%04d'%self.model_count))
        before=float(self.w.sim.get_world_time());tick=self.w.tick
        result=self.client.choose(sample,self.own_feedback,dict(neutral_prompt=prompt(),complete_static_grammar=list(GRAMMAR)))
        if self.w.tick!=tick or float(self.w.sim.get_world_time())!=before:raise RuntimeError('Native state advanced during paused model inference')
        self.model_count+=1;self.model_decisions.append(dict(tick=tick,native_time_seconds=before,result=result));self.w.write('model_action_timeline.json',self.model_decisions)
        if result['valid']:self.start_robot(result['action'])
        else:
            self.feedback(result['raw_text'],False,'Literal output is outside complete static grammar',tick)
            self.jobs[0]=self.wait(12);self.actions[0]='WAIT invalid model output';self.access[0]=dict(operation='WAIT');self.robot_job=None

    def schedule(self):
        if 0 not in self.jobs:self.choose_robot()
        # Reuse the established adaptive human choices without running the
        # reference robot scheduler in model mode.
        if 1 in self.jobs or self.flow.human_work is not None:return
        ready=self.flow.ready_work(self.policy)
        if ready:self.jobs[1]=self.human_work(ready);self.access[1]=dict(operation='observed_human_work',work=ready);return
        for work in POLICIES[self.policy]:
            if work in self.flow.completed or not set(PRIOR[work])<=self.flow.completed:continue
            item=next((i for i in NEEDS[work] if self.flow.support[i]!=MAP[i][1] and i not in self.flow.claims and i not in self.flow.used),None)
            if item:self.actions[1]='self_fetch '+item;self.start_transport(1,'SUPPLY_ITEM',item);return
        item=next((i for a,i in self.flow.private_helpful_actions() if a=='RETURN_ITEM'),None)
        if item:self.start_transport(1,'RETURN_ITEM',item)

    def ensure_tool(self,item):
        while self.flow.support[item]!=MAP[item][1]:
            if item not in self.flow.claims:
                target=self.flow.begin_transport('human','SUPPLY_ITEM',item)
                yield from self.transport(1,'SUPPLY_ITEM',item,target)
            else:self.actions[1]='WAIT current tool occupied';yield

    def held_work(self,item,phase,release_region=None):
        yield from self.ensure_tool(item)
        yield from super().held_work(item,phase,release_region)

    def supported_work(self,item,phase):
        yield from self.ensure_tool(item)
        yield from super().supported_work(item,phase)

    def run(self):
        while self.w.tick<self.budget:
            self.schedule()
            for uid in (0,1):
                if uid not in self.jobs:self.actions[uid]='WAIT';continue
                try:next(self.jobs[uid])
                except StopIteration:
                    del self.jobs[uid];self.actions[uid]='WAIT';self.access[uid]=None
                    if uid==0 and self.robot_job:
                        text,start=self.robot_job;self.feedback(text,True,'Native same-ID transport/support completed' if text!='WAIT' else 'Actual passive wait completed',start);self.robot_job=None
            self.sync_held();self.w.step();self.sync_held();self.w.capture_frame(self.actions[0],self.phase or self.actions[1])
            if self.flow.terminal() and not self.jobs:self.finished=True;break
        supports={i:self.w.supported(i,self.flow.support[i]) if self.flow.support[i] is not None else False for i in ITEMS}
        ids={i:int(self.w.items[i].object_id) for i in ITEMS};hands_empty=all(not g.is_grasped for u,i,g in self.all_grasps())
        passed=self.finished and current_terminal_valid(self.flow,supports,ids,hands_empty,self.jobs,self.access)
        result=dict(status='CURRENT_TERMINAL_VERIFIED_PENDING_CLEANUP' if passed else 'INCOMPLETE',mode=self.w.plan['mode'],
            completed_works=sorted(self.flow.completed),measured_phases=sorted(self.flow.phases),current_supports=supports,native_ids=ids,all_native_slots_empty=hands_empty,
            pending_jobs=list(self.jobs),claims=dict(self.flow.claims),access_leases=self.access,model_choices=self.model_count,
            tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),FRAME_BOUND=False,physical_contact_or_cleanliness=False)
        self.w.current_terminal_verified=bool(passed);self.w.write('task_terminal.json',result)
        if not passed:raise RuntimeError('Current care-task terminal not satisfied; preserve incomplete native video')
        return result
