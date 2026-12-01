"""One fresh paused native FK comparison, not a task/reference rollout."""
import argparse,hashlib,importlib.util,json,math,os,sys,time
from pathlib import Path
S=Path('/home/users/junwoojung/household-state-bench')
N=Path('/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True);ap.add_argument('--execute',action='store_true');a=ap.parse_args()
 assert a.execute and __debug__ and sys.platform.startswith('linux') and sys.version_info[:2]==(3,9) and Path(sys.executable).resolve()==N.resolve()
 assert sha(a.plan)==a.plan_sha256;p=read(a.plan);assert p['kind']=='workspace_paused_all_reaches_prerequisite_v13' and p['max_native_steps']==0 and p['model_calls']==0
 assert sha(__file__)==p['probe_source_sha256'];R=Path(p['repo']);O=Path(p['output']);G=Path(a.plan).parent
 assert R==S/'task_worktrees/workspace-useframe-v3-r13' and O.parent==R/'outputs' and not O.exists()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('LD_LIBRARY_PATH')==str(N.parent.parent/'lib') and os.environ.get('PYTHONNOUSERSITE')=='1'
 assert not any(os.environ.get(k)for k in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE'))
 import fcntl,subprocess
 fd=(S/'outputs/operator_records/pro6000_gpu0.lock').open('a+');fcntl.flock(fd,fcntl.LOCK_EX)
 owner=S/'outputs/operator_records/gpu0_current_owner.json';prior=read(owner)
 for key in('pid','native_pid','parent_pid','server_pid'):
  n=prior.get(key);assert type(n)is not int or not Path('/proc/'+str(n)).exists()
 uuid,free=map(str.strip,subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','));assert uuid==p['gpu_uuid'] and int(free)>=4096
 spec=importlib.util.spec_from_file_location('contract',R/'scripts/run_workspace_useframe_v3_r13.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 descriptor=Path(p['source_contract']['path']);c=module.preflight(R,descriptor,p['source_contract']['sha256']);assert module.valid_task_directory(R)
 seed=p['seed'];assert type(seed)is int and seed!=c['seed'];reg=S/'outputs/operator_records/three_task_seed_reservations';assert not(reg/(str(seed)+'.json')).exists()
 assert p['items']==['keyboard','mouse','laptop','usb_cable'] and p['solver_initialization']=='Single actual joint-limit midpoint'
 save(reg/(str(seed)+'.json'),dict(seed=seed,parent_pid=os.getpid(),contract_sha256=a.plan_sha256,allowed_case_ids=[p['case_id']],scope='PAUSED_DIAGNOSTIC_ONLY_NO_TASK_ACTION'))
 temp=owner.with_suffix('.tmp');temp.write_text(json.dumps(dict(status='RUNNING_WORKSPACE_PAUSED_FK',pid=os.getpid(),gpu_lock_held=True,output=str(O),physical_gpu=0))+'\n');temp.replace(owner)
 w=None;record=dict(kind=p['kind'],seed=seed,scope='One fresh paused Env; four fixed source/destination front points, all8reach segments; no actual transport/ACK, not an exact old carry-state reproduction',status='ERROR',new_fit_passed=False,owned_environment_closed=False,model_calls=0,native_steps=0,comparisons=[])
 try:
  sys.path.insert(0,str(R/'src'))
  from household_state_bench.workspace_useframe_v3_r13 import WorkspaceUseFrameWorld,VERSION
  from household_state_bench.workspace_transport import plan_reach,grip_world,release_target
  controls=dict(version=VERSION,status='FROZEN_ROOT_EXECUTION',runtime_sha256=c['runtime']['sha256'],source_sha256={**c['runtime_source_sha256'],**c['copy_only_sha256']},installed_transition_sources=c['installed_transition_sources'],heartbeat_path=str(G/'heartbeat.json'))
  w=WorkspaceUseFrameWorld.__new__(WorkspaceUseFrameWorld);w.__init__(R,c['runtime']['path'],O,seed,c['private_policy'],controls=controls,mode='reference')
  np=w.np;bot=w.actor(0);clock=float(w.sim.get_world_time());q0=np.asarray(bot.arm_joint_pos).copy();B0=w.mn.Matrix4(bot.base_transformation);F0=w.mn.Matrix4(bot.sim_obj.transformation)
  objects={k:np.asarray(o.transformation).copy()for k,o in w.items.items()}
  def stand(target):
   points=w.route(0,target);snap=np.asarray(points[-1]);bot.base_pos=w.mn.Vector3(snap)
   bot.base_rot=math.atan2(-(target[2]-snap[2]),target[0]-snap[0]);bot.update()
   return snap
  try:
   for key in p['items']:
    row=dict(item=key,success=False,segments=[],event_start=len(w.events))
    try:
     target=grip_world(w,key);source=stand(target)
     fit=plan_reach(w,0,target,item=key,phase='paused_grasp_contract')
     row['segments'].append(dict(phase='grasp',target=target.tolist(),base=source.tolist(),fit_error_m=fit['endpoint_error_m'],steps=fit['steps'],max_ee_step_m=fit['planned_max_ee_step_m'],planned_ee_path=fit['planned_ee_path'],start=fit['start'].tolist(),end=fit['end'].tolist()))
     bot.arm_joint_pos=fit['end'].tolist();bot.update()
     job=dict(grasp_yaw=float(bot.base_rot),grasp_rotation=w.mn.Quaternion(w.items[key].rotation.vector,w.items[key].rotation.scalar),grip_residual=(target-np.asarray(bot.ee_transform(0).translation)).tolist())
     destination=stand(w.destination_root(key));target=release_target(w,0,key,job)
     fit=plan_reach(w,0,target,item=key,phase='paused_release_contract')
     row['segments'].append(dict(phase='release',target=target.tolist(),base=destination.tolist(),fit_error_m=fit['endpoint_error_m'],steps=fit['steps'],max_ee_step_m=fit['planned_max_ee_step_m'],planned_ee_path=fit['planned_ee_path'],start=fit['start'].tolist(),end=fit['end'].tolist()))
     row['success']=True
    except Exception as error:row['error']=repr(error)
    row['event_end']=len(w.events);record['comparisons'].append(row)
    assert float(w.sim.get_world_time())==clock and w.tick==0
    assert all(np.max(np.abs(np.asarray(w.items[k].transformation)-v))<=1e-5 for k,v in objects.items())
   record.update(status='ALL_DECLARED_REACHES_ACCOUNTED',new_fit_passed=len(record['comparisons'])==4 and all(r['success']for r in record['comparisons']),clock=clock,task_success=False)
  finally:
   bot.arm_joint_pos=q0.tolist();bot.sim_obj.transformation=F0;bot.update()
   record['restored_joint_error']=float(np.max(np.abs(np.asarray(bot.arm_joint_pos)-q0)))
   record['restored_base_error']=float(np.max(np.abs(np.asarray(bot.base_transformation)-np.asarray(B0))))
   assert record['restored_joint_error']<=1e-5 and record['restored_base_error']<=1e-5
 except BaseException as error:record['error']=repr(error);raise
 finally:
  try:
   if w is not None and hasattr(w,'env'):
    try:w.close(setup_only=True);record['owned_environment_closed']=True
    except BaseException as error:record['cleanup_error']=repr(error)
   save(G/'probe_result.json',record)
  finally:
   temp=owner.with_suffix('.tmp');temp.write_text(json.dumps(dict(status='RELEASED',pid=None,last_pid=os.getpid(),gpu_lock_held=False,output=str(O)))+'\n');temp.replace(owner);fd.close()
if __name__=='__main__':main()
