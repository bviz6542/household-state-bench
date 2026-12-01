"""Task-owned three-image inputs and continuous exercise reference recorder."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def export_input(out, capture, current, protocol, *, condition='identity_captioned', font_path=None):
    """Never imports a model or loads the family task's prompt/resource."""
    from .family_visualization import make_model_inputs, caption_bird_identities
    if condition not in ('identity_captioned', 'raw_vision', 'current_caption'):
        raise ValueError('Unknown observation condition')
    safe = make_model_inputs(capture, current)
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in ('bird', 'human', 'robot'):
        safe['views'][name].save(out/(name+'.png'))
        files[name] = {'path': name+'.png', 'sha256': sha(out/(name+'.png'))}
    selected = ['bird.png', 'human.png', 'robot.png']
    labels = []
    if condition != 'raw_vision':
        bird, labels = caption_bird_identities(capture,
            object_ids=('barbell', 'yoga_block', 'hand_towel', 'yoga_mat'), font_path=font_path)
        bird.save(out/'model_bird.png'); selected[0] = 'model_bird.png'
    prompt = protocol.get('neutral_prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Explicit exercise neutral prompt required')
    if condition == 'current_caption':
        visible=capture.get('verified_visible_ids')
        if not isinstance(visible,(list,tuple,set)):
            raise ValueError('Current-caption condition needs native visibility attestations; projection alone is insufficient')
        current_facts=dict(safe['public_current'])
        current_facts['current_objects']=[row for row in current_facts.get('current_objects',[])if row['id']in visible]
        if capture.get('human_current_visibility_verified')is not True:
            current_facts['human_action']='UNOBSERVED'
        # Only the generic current-fact whitelist above, never private FSM/GT.
        prompt += '\nCURRENT OBSERVED FACTS\n'+json.dumps(current_facts, ensure_ascii=False)
    (out/'prompt.txt').write_text(prompt, encoding='utf-8')
    record = {'task_id': 'home_exercise_v1', 'condition': condition, 'tick': current['tick'],
        'native_time_seconds': current['native_time_seconds'], 'image_order': ['bird', 'human', 'robot'],
        'selected_images': [{'path': x, 'sha256': sha(out/x)} for x in selected], 'raw_images': files,
        'prompt_sha256': sha(out/'prompt.txt'), 'camera_metadata': capture['cameras'],
        'identity_labels': labels, 'occlusion_visibility_not_established_by_projection': True,
        'model_request_sent': False, 'viewer_progress_in_model_inputs': False,
        'private_policy_or_future_in_prompt': False}
    write_json(out/'metadata.json', record)
    return record


class ExerciseRecorderV2:
    def __init__(self, world, protocol):
        import imageio.v2 as imageio
        self.w, self.protocol = world, protocol
        self.video_name='exercise_'+getattr(world,'execution_mode','reference')+'.mp4'
        self.count, self.previous_tick, self.previous_time = 0, None, None
        self.writer = imageio.get_writer(str(world.out/self.video_name), fps=10,
                                         codec='libx264', quality=7, macro_block_size=1)
        self.stream = (world.out/'frame_metadata.jsonl').open('x', encoding='utf-8')
        self.sample_keys, self.closed = set(), False
        (world.out/'raw_frames').mkdir()
        (world.out/'input_samples').mkdir()

    def capture(self, *, robot_action, human_action, current_objects, work_target=None,
                sample=None, final_hold=False):
        from .family_visualization import compose_frame
        w = self.w
        time = float(w.sim.get_world_time())
        if self.previous_tick is not None:
            if final_hold:
                if w.tick != self.previous_tick or abs(time-self.previous_time) > 1e-8:
                    raise ValueError('Final hold must repeat actual last state')
            elif w.tick != self.previous_tick+1 or time <= self.previous_time:
                raise ValueError('No skipped, duplicated or reordered native tick')
        elif w.tick != 0:
            raise ValueError('Record initial tick before first simulation step')
        views = w.capture_now(work_target)
        current = {'tick': w.tick, 'native_time_seconds': time,
                   'robot_action': str(robot_action), 'human_action': str(human_action),
                   'current_objects': current_objects, 'captions': [], 'final_hold': bool(final_hold)}
        raw = {}
        for name in ('bird', 'human', 'robot'):
            path = w.out/'raw_frames'/('%06d_%s.png' % (self.count, name))
            views['frames'][name].save(path)
            raw[name] = {'path': path.relative_to(w.out).as_posix(), 'sha256': sha(path)}
        # Generic composition only; task-specific human action is observed, no next-task hint.
        frame = compose_frame(views, current, demo_progress={'both_hands_free': w.hands_empty()},
            font_path=w.font, title='HOME EXERCISE | '+getattr(w,'execution_mode','reference').upper())
        self.writer.append_data(w.np.asarray(frame))
        row = {'frame_index': self.count, 'control_tick': w.tick, 'native_time_seconds': time,
               'final_hold': bool(final_hold), 'raw_views': raw, 'cameras': views['cameras'],
               'projected_labels': views.get('projected_labels', []),
               'actual_events_through': len(w.events), 'actual_robot_action': str(robot_action),
               'actual_human_action': str(human_action), 'viewer_frame_is_model_input': False}
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n'); self.stream.flush()
        if sample is not None and sample not in self.sample_keys:
            export_input(w.out/'input_samples'/sample, views, current, self.protocol, font_path=w.font)
            self.sample_keys.add(sample)
        self.previous_tick, self.previous_time = w.tick, time
        self.count += 1

    def close(self):
        if self.closed: return
        self.writer.close(); self.stream.close(); self.closed = True
        write_json(self.w.out/'recording_manifest.json', {'frames': self.count, 'fps': 10,
            'video': self.video_name, 'video_sha256': sha(self.w.out/self.video_name),
            'frame_metadata_sha256': sha(self.w.out/'frame_metadata.jsonl'),
            'raw_images_saved_each_tick': True, 'native_time_is_not_video_or_wall_time': True,
            'post_encoding_decode_and_independent_source_alignment': 'PENDING'})
