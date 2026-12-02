"""R15 mechanics with one explicit current-state tool-feedback condition.

The intervention changes only the text of an existing rejected MOVE, and only
when that requested object is already released/stable at its public target.
It does not select another action, read a human plan, or repair model output.
"""
import hashlib
import json
from pathlib import Path

from .workspace_workflow import DESTINATIONS
from .workspace_useframe_v3_r15 import WorkspaceUseFrameWorld, VERSION
from .public_scene_qwen import public_request

CONDITION = 'already_at_requested_destination_feedback_v1'


def rejection_detail(item, observation, original):
    if original != 'Transport precondition not met' or item not in DESTINATIONS:
        return None
    destination = DESTINATIONS[item]  # Static public task, not a private plan.
    if (observation['supports'][item] != destination
            or observation['held_by'][item] is not None
            or observation['stable'][item] is not True):
        return None
    return ('ALREADY_AT_REQUESTED_DESTINATION: '+item+
            ' is already released and stable at '+destination+
            '; no transport was performed.')


class FirstInputMatchClient:
    """Gate, rather than alter, the first actual request against saved R15."""
    def __init__(self, client, baseline_request, baseline_sha256, out):
        self.client, self.baseline = client, Path(baseline_request)
        self.baseline_sha256, self.out, self.checked = baseline_sha256, Path(out), False

    def choose(self, sample_dir, feedback, protocol):
        if not self.checked:
            raw = self.baseline.read_bytes()
            if hashlib.sha256(raw).hexdigest() != self.baseline_sha256:
                raise RuntimeError('Pinned baseline first request changed')
            current, receipt = public_request(sample_dir, feedback, protocol, self.client.max_tokens)
            metadata = json.loads((Path(sample_dir)/'metadata.json').read_text(encoding='utf-8'))
            equal = current == json.loads(raw)
            proof = dict(condition=CONDITION, same_first_public_request=equal,
                baseline_request_sha256=self.baseline_sha256, current_tick=metadata['tick'],
                actual_current_image_sha256=[r['sha256'] for r in metadata['model_images']],
                own_feedback_empty=not feedback, model_calls_by_this_gate=0,
                scope='Exact initial public payload only; not whole future state/trajectory equivalence')
            with (self.out/'first_input_match.json').open('x', encoding='utf-8') as f:
                json.dump(proof, f, indent=2); f.write('\n')
            if not equal or metadata['tick'] != 0 or feedback:
                raise RuntimeError('INITIAL_INPUT_MISMATCH_NO_GENERATION_NO_RETRY')
            self.checked = True
        return self.client.choose(sample_dir, feedback, protocol)


class WorkspaceFeedbackWorld(WorkspaceUseFrameWorld):
    def __init__(self, *args, **kwargs):
        self.feedback_interventions = []
        super().__init__(*args, **kwargs)
        compose = self.compose
        def labelled(views, current, progress=None, **options):
            options['mode'] = 'model_evaluation' if self.mode == 'qwen' else 'scripted_reference'
            viewer = dict(current)
            viewer['captions'] = list(current.get('captions', []))+['VIEWER ONLY CONDITION: '+CONDITION]
            return compose(views, viewer, progress, **options)
        self.compose = labelled
        self.write('feedback_condition.json', dict(condition=CONDITION,
            factor='Only own-action ALREADY_AT_REQUESTED_DESTINATION rejection detail',
            state_source='Authoritative current native tool precondition; explicitly assisted feedback condition',
            unchanged=['three images', 'static prompt/grammar', 'last8 own feedback schema',
                'all action/precondition semantics', 'literal waits', 'work/motion', 'budget/admission'],
            future_plan_read=False, recommended_action=False, output_repair=False, hardmask=False,
            other_changes='Viewer-only condition/mode label; no model-input image change'))

    def start_transport(self, uid, key):
        observation = self.observation() if uid == 0 else None
        clock = float(self.sim.get_world_time())
        try:
            return super().start_transport(uid, key)
        except (ValueError, RuntimeError) as error:
            detail = rejection_detail(key, observation, str(error)) if uid == 0 else None
            if detail is None:
                raise
            if float(self.sim.get_world_time()) != clock:
                raise RuntimeError('Rejected transport advanced native time') from error
            self.feedback_interventions.append(dict(tick=self.tick, native_time_seconds=clock,
                requested_item=key, requested_destination=DESTINATIONS[key], original_detail=str(error),
                new_detail=detail, current_support=observation['supports'][key],
                current_holder=observation['held_by'][key], current_stable=observation['stable'][key],
                recommendation_given=False, hidden_human_plan_read=False))
            self.write('feedback_interventions.json', self.feedback_interventions)
            raise type(error)(detail) from error

