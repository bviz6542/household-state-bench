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
 assert sha(a.plan)==a.plan_sha256;p=read(a.plan);assert p['kind']=='workspace_paused_human_reach_prerequisite_v14' and p['max_native_steps']==0 and p['model_calls']==0
 assert sha(__file__)==p['probe_source_sha256'];R=Path(p['repo']);O=Path(p['output']);G=Path(a.plan).parent
 assert R==S/'task_worktrees/workspace-useframe-v3-r14' and O.parent==R/'outputs' and not O.exists()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('LD_LIBRARY_PATH')==str(N.parent.parent/'lib') and os.environ.get('PYTHONNOUSERSITE')=='1'
 assert not any(os.environ.get(k)for k in('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONOPTIMIZE'))
 import fcntl,subprocess
 fd=(S/'outputs/operator_records/pro6000_gpu0.lock').open('a+');fcntl.flock(fd,fcntl.LOCK_EX)
 owner=S/'outputs/operator_records/gpu0_current_owner.json';prior=read(owner)
 for key in('pid','native_pid','parent_pid','server_pid'):
  n=prior.get(key);assert type(n)is not int or not Path('/proc/'+str(n)).exists()
 uuid,free=map(str.strip,subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','));assert uuid==p['gpu_uuid'] and int(free)>=4096
 spec=importlib.util.spec_from_file_location('contract',R/'scripts/run_workspace_useframe_v3_r14.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 descriptor=Path(p['source_contract']['path']);c=module.preflight(R,descriptor,p['source_contract']['sha256']);assert module.valid_task_directory(R)
 seed=p['seed'];assert type(seed)is int and seed!=c['seed'];reg=S/'outputs/operator_records/three_task_seed_reservations';assert not(reg/(str(seed)+'.json')).exists()
 assert sha(p['fixture']['path'])==p['fixture']['sha256'];fixture=read(p['fixture']['path'])
 save(reg/(str(seed)+'.json'),dict(seed=seed,parent_pid=os.getpid(),contract_sha256=a.plan_sha256,allowed_case_ids=[p['case_id']],scope='PAUSED_DIAGNOSTIC_ONLY_NO_TASK_ACTION'))
 temp=owner.with_suffix('.tmp');temp.write_text(json.dumps(dict(status='RUNNING_WORKSPACE_PAUSED_FK',pid=os.getpid(),gpu_lock_held=True,output=str(O),physical_gpu=0))+'\n');temp.replace(owner)
 w=None;record=dict(kind=p['kind'],seed=seed,scope='One saved original human FK start, originaltarget and unchangedsolver; freshfittedcurve becauseoldendpoint wasnotstored. No exactoldcurve or full episode/controller/object replay claim.',status='ERROR',new_fit_passed=False,owned_environment_closed=False,model_calls=0,native_steps=0,comparisons=[])
 try:
  sys.path.insert(0,str(R/'src'))
  from household_state_bench.workspace_useframe_v3_r14 import WorkspaceUseFrameWorld,VERSION
  from household_state_bench.workspace_transport import human_plan,apply_reach
  from household_state_bench.workspace_human_reach_v14 import set_fraction,validate_path
  from household_state_bench.workspace_transition_state import native_state
  controls=dict(version=VERSION,status='FROZEN_ROOT_EXECUTION',runtime_sha256=c['runtime']['sha256'],source_sha256={**c['runtime_source_sha256'],**c['copy_only_sha256']},installed_transition_sources=c['installed_transition_sources'],heartbeat_path=str(G/'heartbeat.json'))
  w=WorkspaceUseFrameWorld.__new__(WorkspaceUseFrameWorld);w.__init__(R,c['runtime']['path'],O,seed,c['private_policy'],controls=controls,mode='reference')
  np=w.np;a=w.actor(1);original=(list(a.sim_obj.joint_positions),w.mn.Matrix4(a.offset_transform),w.mn.Matrix4(a.base_transformation));clock=float(w.sim.get_world_time());objects={k:np.asarray(o.transformation).copy()for k,o in w.items.items()}
  try:
   start=w._apply_state(fixture['start']);plan=human_plan(w,np.asarray(fixture['target']));n=fixture['old_steps'];i=fixture['old_rejected_index']
   set_fraction(w,plan,(i-1)/n);first=np.asarray(a.ee_transform(0).translation).copy();set_fraction(w,plan,i/n);last=np.asarray(a.ee_transform(0).translation).copy()
   old_delta=float(np.linalg.norm(last-first));old_match=float(np.linalg.norm(last-np.asarray(fixture['old_first']['actual_ee'])))
   record.update(old_segment_delta_m=old_delta,old_saved_EE_reproduction_error_m=old_match,endpoint_error_m=plan['endpoint_error_m'])
   record.update(saved_original_segment_delta_m=fixture['old_first']['delta_m'],old_curve_exactly_reproduced=bool(old_match<=1e-5),original_curve_endpoint_not_saved=True,restored_start_errors={k:float(np.max(np.abs(np.asarray(start[k])-fixture['start'][k])))for k in ('F','B','O','C','q')})
   # Same measured start/target, but a fresh iterative FK solve need not recover
   # the unsaved old endpoint/curve. Preserve this mismatch, validate the new path.
   a.set_joint_transform(*plan['start']);a.update();validate_path(w,plan)
   plan.update(index=0,previous_ee=np.asarray(a.ee_transform(0).translation).copy(),item='keyboard',phase='PAUSED_HUMAN_REACH_DIAGNOSTIC',target=np.asarray(fixture['target']))
   for reverse in (False,True):
    plan['index']=0;plan['previous_ee']=np.asarray(a.ee_transform(0).translation).copy()
    for _ in range(plan['steps']):apply_reach(w,1,plan,reverse=reverse)
   assert float(w.sim.get_world_time())==clock and w.tick==0
   assert all(np.max(np.abs(np.asarray(w.items[k].transformation)-v))<=1e-5 for k,v in objects.items())
   after=native_state(w)
   record.update(status='SINGLE_HUMAN_REACH_PATH_PASS',new_fit_passed=True,new_steps=plan['steps'],old_steps=n,new_maxima=plan['planned_human_maxima'],planned_states=plan['planned_human_states'],restored_F_error=float(np.max(np.abs(np.asarray(after['F'])-start['F']))),restored_q_error=float(np.max(np.abs(np.asarray(after['q'])-start['q']))),task_success=False,clock=clock)
   assert record['restored_F_error']<=1e-5 and record['restored_q_error']<=1e-5
  finally:a.set_joint_transform(*original);a.update()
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
