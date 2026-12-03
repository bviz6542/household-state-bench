"""Qwen-only controller on the unchanged, completed natural-carry V5 world.

The human scheduler, all motion/transport guards and the native clock remain
inherited. No oracle help-set, human intention or reference trace enters Qwen.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .workspace_natural_carry_v5 import NaturalCarryWorkspaceWorld
from .workspace_seated_flow_v4 import ITEMS, DESTINATIONS

GRAMMAR = tuple('MOVE '+key+' '+DESTINATIONS[key] for key in ITEMS) + ('WAIT',)


def public_protocol(repo, protocol_path=None):
    path = Path(repo)/(protocol_path or NaturalCarryWorkspaceWorld.PROTOCOL)
    protocol = json.loads(path.read_text(encoding='utf-8'))
    if any(line not in protocol['neutral_prompt'].splitlines() for line in GRAMMAR):
        raise ValueError('Every fixed V5 command must be present in the static mission')
    # This complete catalog is constant, never filtered by current prerequisites.
    protocol['complete_static_grammar'] = list(GRAMMAR)
    return protocol


def export_input(world, directory, views, current):
    from .family_visualization import make_model_inputs, caption_bird_identities
    protocol = public_protocol(world.repo, world.PROTOCOL)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    packet = make_model_inputs(views, current)
    rows, raw = [], []
    for name in ('bird', 'human', 'robot'):
        path = directory/(name+'.png')
        packet['views'][name].save(path, format='PNG')
        row = dict(view=name, path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        raw.append(row)
        rows.append(dict(row))
    image, labels = caption_bird_identities(views, object_ids=protocol['object_ids'])
    path = directory/'model_bird.png'
    image.save(path, format='PNG')
    rows[0].update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    prompt = protocol['neutral_prompt']
    (directory/'prompt.txt').write_text(prompt, encoding='utf-8')
    metadata = dict(schema=getattr(world, 'INPUT_SCHEMA', 'workspace_natural_carry_v5_qwen_input_v1'),
        tick=current['tick'], native_time_seconds=current['native_time_seconds'],
        image_order=['bird', 'human', 'robot'], raw_images=raw, model_images=rows,
        identity_captions=labels, cameras=views['cameras'],
        protocol_sha256=hashlib.sha256((world.repo/world.PROTOCOL).read_bytes()).hexdigest(),
        prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        private_policy_supplied=False, viewer_progress_supplied=False,
        complete_static_grammar=list(GRAMMAR), model_request_sent=False)
    (directory/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return metadata, protocol


class QwenWorkspaceV5World(NaturalCarryWorkspaceWorld):
    """Same native V5 mechanics with only the robot controller replaced."""
    VIEWER_TITLE = 'Workspace natural carry V5 | QWEN27B MODEL EVALUATION'
    REJECTED_PRECONDITIONS = frozenset({'Actor busy', 'Actor/item already owned',
        'Actor already holding a task object', 'Human busy',
        'Transport precondition not met', 'Object held or leased for human work'})
    INVALID_WAIT_DETAIL = 'Literal output rejected; ten actual native control intervals, no repair'
    WAIT_DETAIL = 'Ten actual V5 control intervals; measured native time retained'

    def __init__(self, *args, **kwargs):
        # Keep the qualified reference constructor and its original mode gate.
        # No robot decision occurs during that constructor.
        super().__init__(*args, **kwargs)
        self.mode = 'qwen'
        self.max_decisions = 64
        original = self.compose
        def model_viewer(*args, **kwargs):
            kwargs.update(title=self.VIEWER_TITLE, mode='model_evaluation')
            return original(*args, **kwargs)
        self.compose = model_viewer
        config = json.loads((self.out/'run_config.json').read_text(encoding='utf-8'))
        config.update(controller='qwen', runtime_version=self.VERSION,
            model_adapter='workspace_qwen_v5', max_model_choices=64,
            max_suffix_tokens=192, reasoning=False, training=False,
            source_main_commit=self.controls['main_commit'])
        self.write('run_config.json', config)

    def _wait(self, action, start, outcome, success, detail):
        self.robot_pending = dict(action=action, start=start,
            remaining=self.wait_intervals, outcome=outcome, success=success, detail=detail)

    def _schedule_robot(self):
        if 0 in self.jobs or self.robot_pending is not None:
            return
        if len(self.decisions) >= self.max_decisions:
            self._wait('LITERAL_PASSIVE_WAIT_AFTER_CAP', self.tick,
                'PASSIVE_WAIT_COMPLETED', False, 'No model generation; fixed64-choice cap')
            return
        if self.robot_client is None:
            raise RuntimeError('Explicit parent-owned Qwen client missing')
        now = float(self.sim.get_world_time())
        views = self.capture_now()
        current = dict(tick=int(self.tick), native_time_seconds=now,
            frame_id=int(self.frames), ack_id=len(self.events), captions=[], current_objects=[])
        directory = self.out/'model_inputs'/('decision_%04d'%len(self.decisions))
        metadata, protocol = export_input(self, directory, views, current)
        self.policy_requests += 1
        self._operator_heartbeat('POLICY_REQUEST')
        try:
            reply = self.robot_client.choose(directory, self.robot_feedback[-8:], protocol)
        finally:
            self._operator_heartbeat('IDLE')
        if float(self.sim.get_world_time()) != now:
            raise RuntimeError('Model inference advanced native time')
        self.decisions.append(dict(index=len(self.decisions), tick=self.tick,
            native_time_seconds=now, sample=directory.relative_to(self.out).as_posix(),
            reply=reply, controller='qwen', inference_advanced_native_time=False,
            selected_image_hashes=[r['sha256'] for r in metadata['model_images']]))
        self.write('model_decisions.json', self.decisions)
        raw = reply.get('raw_text', '')
        action = reply.get('action') if reply.get('valid') is True else None
        start = self.tick
        if action not in GRAMMAR:
            self._wait(str(raw), start, 'INVALID_OUTPUT', False,
                self.INVALID_WAIT_DETAIL)
            return
        if action == 'WAIT':
            self._wait(action, start, 'WAIT_COMPLETED', True,
                self.WAIT_DETAIL)
            return
        _, key, destination = action.split()
        if DESTINATIONS[key] != destination:
            raise RuntimeError('Static catalog destination differs')
        claims_before, jobs_before = deepcopy(self.flow.claims), set(self.jobs)
        try:
            self.start_transport(0, key)
        except (ValueError, RuntimeError) as error:
            if self.flow.claims != claims_before or set(self.jobs) != jobs_before:
                raise
            if str(error) not in self.REJECTED_PRECONDITIONS and not str(error).startswith('BUSY:'):
                # SDK/geometry/implementation faults are unscored runtime
                # interruptions, not negative model-action feedback.
                raise
            self._wait(action, start, 'REJECTED_PRECONDITION', False,
                'Current native precondition rejected; literal WAIT: '+str(error))
            return
        self.jobs[0].update(public_action=action, decision_tick=start)

    def run(self):
        import imageio.v2 as imageio
        self.writer = imageio.get_writer(str(self.out/'workspace_qwen.mp4'),
            fps=round(1/self.dt), codec='libx264', quality=7, macro_block_size=1)
        self.render('initial', export_sample=True)
        self._last_captured_tick = self.tick
        try:
            self._run_intervals()
        except BaseException as error:
            self.error = repr(error)
            if self.tick > self._last_captured_tick:
                self.render('failure_actual_current')
            raise
        self.render('final', record=False, export_sample=True)
        for _ in range(20):
            self.render(final_hold=True)

    def close(self, setup_only=False):
        try:
            super().close(setup_only=setup_only)
        finally:
            if hasattr(self, 'out') and (self.out/'result.json').is_file():
                row = json.loads((self.out/'result.json').read_text(encoding='utf-8'))
                row.update(runtime_version=self.VERSION, controller='qwen',
                    model_calls=self.policy_requests, model_responses_received=len(self.decisions),
                    max_model_choices=64, decision_cap_reached=len(self.decisions)>=64,
                    source_main_commit=self.controls['main_commit'], training=False,
                    model_call_semantics='Actual client attempts; inspect saved request/response/error',
                    video='workspace_qwen.mp4')
                self.write('result.json', row)
