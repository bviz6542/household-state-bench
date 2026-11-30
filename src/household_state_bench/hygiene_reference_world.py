"""Task-only uncut recorder; common cameras and component world stay unchanged."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path

from .hygiene_native_world import HygieneWorld


def validate_frame_timeline(rows,final_tick,dt):
    if type(final_tick) is not int or final_tick<0 or len(rows)!=final_tick+1:raise ValueError('Uncut tick0..final frame sequence required')
    if type(dt) not in (int,float) or not math.isfinite(dt) or dt<=0:raise ValueError('Finite positive native dt required')
    start=rows[0]['native_time_seconds']
    for tick,row in enumerate(rows):
        if row.get('tick')!=tick or row.get('frame_index')!=tick or row.get('final_hold') is not False:
            raise ValueError('Missing, duplicate, reordered or presentation-hold frame')
        current=row.get('native_time_seconds')
        if type(current) not in (int,float) or not math.isfinite(current) or abs(current-(start+tick*dt))>1e-6:
            raise ValueError('Frame/native-clock sequence differs')
        if row.get('capture_time_before')!=current or row.get('capture_time_after')!=current:
            raise ValueError('Camera capture advanced simulation time')
        if set(row.get('cameras',{}))!={'bird','human','robot'} or len(row.get('model_images',[]))!=3:
            raise ValueError('Exactly three current model-camera inputs required')
        if row.get('same_native_state_three_images') is not True or row.get('model_input_is_viewer_frame') is not False:
            raise ValueError('Raw current input/viewer separation missing')
        if len(row.get('input_metadata_sha256',''))!=64 or len(row.get('viewer_png_sha256',''))!=64:
            raise ValueError('Raw-input and viewer evidence links required')
    return dict(frames=len(rows),initial_tick=0,final_tick=final_tick,all_ticks_present=True,
                same_native_state_three_images=True,viewer_not_model_input=True)


def validate_saved_frame_files(out,rows,condition):
    out=Path(out);checked=0
    expected=['model_bird.png' if condition=='identity_captioned' else 'bird.png','human.png','robot.png']
    allowed={'bird.png','human.png','robot.png','model_bird.png','prompt.txt'}
    for row in rows:
        folder=out/'inputs'/('%06d'%row['tick']);metadata=folder/'metadata.json'
        if hashlib.sha256(metadata.read_bytes()).hexdigest()!=row['input_metadata_sha256']:raise ValueError('Raw metadata changed after capture')
        value=json.loads(metadata.read_text(encoding='utf-8'))
        if value['model_images']!=expected or row['model_images']!=expected or value['condition']!=condition:
            raise ValueError('Model input camera order/condition differs')
        if value['tick']!=row['tick'] or value['native_time_seconds']!=row['native_time_seconds'] or value.get('viewer_overlay_is_model_input') is not False:
            raise ValueError('Raw model input state/viewer boundary differs')
        for name,digest in value['hashes'].items():
            if name not in allowed or hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:raise ValueError('Raw input file changed or unsafe name')
            checked+=1
        if not set(expected+['prompt.txt'])<=set(value['hashes']):raise ValueError('Raw input file hash inventory incomplete')
        viewer=out/'frames'/('%06d.png'%row['tick'])
        if hashlib.sha256(viewer.read_bytes()).hexdigest()!=row['viewer_png_sha256']:raise ValueError('Viewer source frame changed')
    return dict(raw_input_files_rehashed=checked,viewer_sources_rehashed=len(rows))


class HygieneReferenceWorld(HygieneWorld):
    def __init__(self,repo,plan,out,*,plan_sha256,pre_native_receipts):
        self.reference_plan=plan
        super().__init__(repo,plan['runtime'],plan['layout'],out,plan['seed'],component=False,
            frozen=dict(plan=plan,plan_sha256=plan_sha256,pid=os.getpid(),physical_gpu=0,
                gpu_uuid=plan['gpu_uuid'],pre_native_input_receipts=pre_native_receipts))
        # Preserve the base authoring record while labeling the new attempt's
        # scope explicitly; no original PARTNR goal set is being evaluated.
        (self.out/'initialization_scope.json').write_bytes((self.out/'scope.json').read_bytes())
        self.write('scope.json',dict(reference_rollout=True,scripted_reference=True,model_runs=0,
            scenario_id='after_work_hygiene_v1',new_custom_workflow=True,initial_work_commits=0,
            source_scene_episode_id=self.layout['source_episode_id'],original_PARTNR_task_evaluation=False,
            initialized_empty_scene_then_manually_authored_objects=True,
            care_gesture_abstraction_not_fluid_or_medical_simulation=True,native_ready=False))
        # Full source/plan validation already checks these fields. No invented
        # approaches/camera values or runtime geometry search fill omissions.
        for key in ('approach_offsets_m','reference_overhead','reference_human_work_target'):
            if key not in self.layout:raise ValueError('Frozen explicit full-reference control missing: '+key)
        import imageio.v2 as imageio
        self.imageio=imageio;self.frame_rows=[];self.frame_count=0
        self.frame_log=(self.out/'frame_metadata.jsonl').open('x',encoding='utf-8')
        self.writer=imageio.get_writer(str(self.out/'hygiene_reference.mp4'),fps=10,codec='libx264',quality=7,macro_block_size=1)
        self.public_robot_feedback=[]

    def work_view_target(self):
        """Frozen actor-local camera target derived from current visible pose."""
        row=self.layout['reference_human_work_target'];actor=self.actor(1)
        if row['mode']!='observed_human_root_plus_offset':raise ValueError('No future target camera selection')
        x,y,z=row['offset_m'];yaw=float(actor.base_rot)
        forward=self.np.asarray([math.cos(yaw),0,-math.sin(yaw)]);right=self.np.cross(forward,[0,1,0])
        return (self.np.asarray(actor.base_pos)+forward*x+self.np.asarray([0,y,0])+right*z).tolist()

    def capture_frame(self,action='WAIT',phase=None):
        from .family_visualization import capture_native_views,compose_frame
        from .hygiene_protocol import export_inputs
        before=float(self.sim.get_world_time());tick=self.tick
        if tick!=self.frame_count:raise ValueError('Full recorder never skips/repeats a native tick')
        def actor(uid):
            a=self.actor(uid);yaw=float(a.base_rot)
            return dict(position=list(a.base_pos),forward=[math.cos(yaw),0,-math.sin(yaw)])
        labels=[dict(key=k,label=k,world_point=list(v.translation)) for k,v in self.items.items()]
        labels += [dict(key=k,label=k,world_point=v['anchor'].tolist()) for k,v in self.region.items()]
        labels += [dict(key=k,label=k,world_point=list(self.actor(i).base_pos)) for i,k in ((0,'robot'),(1,'human'))]
        views=capture_native_views(self.sim,robot=actor(0),human=actor(1),overhead=self.layout['reference_overhead'],
            labels=labels,human_work_target=self.work_view_target(),visualizers=self.visualizers)
        after=float(self.sim.get_world_time())
        if before!=after or self.tick!=tick:raise RuntimeError('Capturing current views advanced native state')
        self.visualizers=views['visualizers']
        current=dict(tick=tick,native_time_seconds=before,robot_action=action,human_action=phase or 'observed idle',captions=[])
        folder=self.out/'inputs'/('%06d'%tick)
        raw=export_inputs(folder,views,current,condition=self.reference_plan['observation_condition'])
        # Display-only work ACK summaries are added after exporting raw inputs.
        # Selected policy, future work priority and private helpful sets are never
        # passed to export_inputs or projected identity labels.
        viewer=copy.deepcopy(current)
        viewer['captions']=['Observed work ACKs: '+', '.join(sorted(self.flow.completed)),
            'Authored kinematic care gestures; no fluid, oral/skin contact or medical cleanliness proof.']
        frame=compose_frame(views,viewer,title='After-work hygiene | SCRIPTED REFERENCE')
        path=self.out/'frames'/('%06d.png'%tick);frame.save(path);self.writer.append_data(self.np.asarray(frame))
        row=dict(tick=tick,native_time_seconds=before,frame_index=self.frame_count,capture_time_before=before,capture_time_after=after,
            same_native_state_three_images=True,cameras=views['cameras'],model_images=raw['model_images'],
            input_metadata_sha256=hashlib.sha256((folder/'metadata.json').read_bytes()).hexdigest(),
            prompt_sha256=raw['hashes']['prompt.txt'],viewer_png_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            model_input_is_viewer_frame=False,final_hold=False,observed_robot_action=action,observed_human_action=phase)
        if self.frame_rows and row['prompt_sha256']!=self.frame_rows[0]['prompt_sha256']:
            raise ValueError('Reference full public mission/action prompt must stay static')
        self.frame_rows.append(row);self.frame_log.write(json.dumps(row)+'\n');self.frame_log.flush();self.frame_count+=1

    def close(self):
        video_errors=[]
        for name in ('writer','frame_log'):
            try:
                if hasattr(self,name):getattr(self,name).close()
            except BaseException as error:video_errors.append(dict(stage=name+'_close',error=repr(error)))
        # Close the actual owned Gym even if writer/logging/decoding fails.
        receipt=super().close();receipt['errors'].extend(video_errors)
        if hasattr(self,'writer') and not video_errors:
            try:
                timeline=validate_frame_timeline(self.frame_rows,self.tick,self.dt)
                files=validate_saved_frame_files(self.out,self.frame_rows,self.reference_plan['observation_condition'])
                reader=self.imageio.get_reader(str(self.out/'hygiene_reference.mp4'))
                try:
                    decoded=0;shapes=set()
                    for frame in reader:decoded+=1;shapes.add(tuple(frame.shape))
                finally:reader.close()
                if decoded!=self.frame_count or len(shapes)!=1:raise RuntimeError('Uncut video decode count/shape differs')
                self.write('video_receipt.json',dict(**timeline,**files,encoded_frames=decoded,decoded_shapes=[list(s) for s in shapes],
                    all_frames_CPU_decoded=True,uncut=True,fps=10,source_video='hygiene_reference.mp4',
                    reference_current_terminal_verified=getattr(self,'reference_current_terminal_verified',False),
                    native_time_is_not_walltime=True,model_result=False,
                    sha256=hashlib.sha256((self.out/'hygiene_reference.mp4').read_bytes()).hexdigest()))
            except BaseException as error:
                receipt['errors'].append(dict(stage='video_and_timeline_audit',error=repr(error)))
                try:self.write('video_partial.json',dict(error=repr(error),source_frames=getattr(self,'frame_count',0),reference_complete=False))
                except BaseException:pass
        return receipt
