"""Frozen Qwen3-VL policy for explicit, task-dependent native skill candidates.

This is a new generic BASE evaluation interface. The five-glass LoRA adapters
are deliberately not loaded: their action labels have a different meaning.
"""
import base64
import binascii
import hashlib
import io
import json
import math
import os
from pathlib import Path


MODEL_ID = 'Qwen/Qwen3-VL-8B-Instruct'
REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
LABELS = tuple('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
OBS_KEYS = {'instruction', 'world_description', 'rgb_jpeg', 'candidates', 'feedback'}
GENERATION_OBS_KEYS = {'instruction', 'world_description', 'rgb_jpeg', 'tools', 'feedback'}
CANDIDATE_KEYS = {'label', 'skill', 'argument', 'description'}
FEEDBACK_KEYS = {'action_label', 'skill', 'argument', 'response', 'duration'}
ROBOT_SKILLS = ('Rearrange', 'Navigate', 'Explore', 'Pick', 'Place', 'Wait', 'Done')


def _text(value, name, *, empty=True):
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(name + ' must be a string' + ('' if empty else ' with content'))


def validate_observation(obs):
    """Reject hidden evaluator/teacher channels rather than silently dropping them."""
    if not isinstance(obs, dict) or set(obs) != OBS_KEYS:
        raise ValueError('Unexpected observation fields; only current visible inputs are allowed')
    _text(obs['instruction'], 'instruction', empty=False)
    _text(obs['world_description'], 'world_description')
    _text(obs['rgb_jpeg'], 'rgb_jpeg', empty=False)
    try:
        raw = base64.b64decode(obs['rgb_jpeg'], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('rgb_jpeg must be base64 encoded image bytes') from exc
    if not raw:
        raise ValueError('Empty image bytes')
    candidates = obs['candidates']
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 26:
        raise ValueError('Expected between one and26 native skill candidates')
    seen = set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) != CANDIDATE_KEYS:
            raise ValueError('Unexpected candidate fields')
        label = candidate['label']
        if label not in LABELS or label in seen:
            raise ValueError('Candidate labels must be unique capital letters A through Z')
        seen.add(label)
        _text(candidate['skill'], 'candidate skill', empty=False)
        _text(candidate['description'], 'candidate description', empty=False)
        if candidate['argument'] is not None:
            _text(candidate['argument'], 'candidate argument')
    feedback = obs['feedback']
    if not isinstance(feedback, list):
        raise ValueError('feedback must be a list of past executed actions')
    for row in feedback:
        if not isinstance(row, dict) or set(row) != FEEDBACK_KEYS:
            raise ValueError('Unexpected feedback fields')
        if row['action_label'] not in LABELS:
            raise ValueError('Invalid past action label')
        _text(row['skill'], 'feedback skill', empty=False)
        if row['argument'] is not None:
            _text(row['argument'], 'feedback argument')
        _text(row['response'], 'feedback response')
        if type(row['duration']) is not int or row['duration'] < 0:
            raise ValueError('Past duration must be a nonnegative integer native step count')
    return raw


def prompt_text(obs):
    validate_observation(obs)
    visible = {
        'task_instruction': obs['instruction'],
        'current_world_description': obs['world_description'],
        'available_native_skill_candidates': obs['candidates'],
        'past_execution_feedback': obs['feedback'][-8:],
    }
    return (
        'You control only the robot in a human-robot collaboration task in a3D house. '
        'Use the current rendered image, current observed world description, task instruction '
        'and past execution feedback to select the next useful robot action. '
        'The human may act concurrently. Consider task ordering, agent capabilities and '
        'observed progress. Select exactly one of the available native skill candidates. '
        'A candidate being available does not imply that it helps the task or will succeed. '
        'Output only its single capital-letter label, without explanations or punctuation.\n'
        + json.dumps(visible, ensure_ascii=False, separators=(',', ':'))
    )


def validate_generation_observation(obs):
    """Free-form planning observes the same bounded, non-oracle channels."""
    if not isinstance(obs, dict) or set(obs) != GENERATION_OBS_KEYS:
        raise ValueError('Unexpected free-form observation fields')
    _text(obs['instruction'], 'instruction', empty=False)
    _text(obs['world_description'], 'world_description')
    _text(obs['tools'], 'robot tools', empty=False)
    _text(obs['rgb_jpeg'], 'rgb_jpeg', empty=False)
    try:
        raw = base64.b64decode(obs['rgb_jpeg'], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('rgb_jpeg must be base64 encoded image bytes') from exc
    if not raw:
        raise ValueError('Empty image bytes')
    if not isinstance(obs['feedback'], list):
        raise ValueError('feedback must be a list of past executed actions')
    required = FEEDBACK_KEYS - {'action_label'}
    for row in obs['feedback']:
        if not isinstance(row, dict) or not required <= set(row) <= FEEDBACK_KEYS:
            raise ValueError('Unexpected free-form feedback fields')
        if 'action_label' in row and row['action_label'] not in LABELS:
            raise ValueError('Invalid optional past action label')
        _text(row['skill'], 'feedback skill', empty=False)
        if row['argument'] is not None:
            _text(row['argument'], 'feedback argument')
        _text(row['response'], 'feedback response')
        if type(row['duration']) is not int or row['duration'] < 0:
            raise ValueError('Past duration must be a nonnegative integer native step count')
    return raw


def generation_prompt_text(obs):
    validate_generation_observation(obs)
    visible = {
        'task_instruction': obs['instruction'],
        'robot_tool_descriptions': obs['tools'],
        'current_world_description': obs['world_description'],
        'past_execution_feedback': obs['feedback'][-8:],
    }
    return (
        'You control Agent_0, the robot, collaborating with a human in a3D house. '
        'Use the current rendered image, observed world description, task instruction and '
        'past execution feedback to choose exactly one next high-level action. '
        'The human may act concurrently. Respect task ordering, observed progress and '
        'agent capabilities. Use only these robot tools: ' + ', '.join(ROBOT_SKILLS) + '. '
        'The robot cannot Clean; only the human can clean objects. Never assign actions '
        'to the human and never output Agent_1_Action. Use exact entity names from the '
        'observed world. Output exactly one line in this format, without explanations, '
        'markdown or a Thought section: Agent_0_Action: Tool[arguments]. '
        'Use Wait[] to wait or Done[] only when the task is complete. '
        'For Rearrange use Rearrange[object, on, destination, None, None] when no additional '
        'spatial condition is requested; use tool arguments specified in the provided descriptions.\n'
        + json.dumps(visible, ensure_ascii=False, separators=(',', ':'))
    )


class GenericCandidateVLM:
    def __init__(self, model_path, revision=REVISION):
        if revision != REVISION:
            raise ValueError('This evaluation is pinned to the declared Qwen3-VL revision')
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise RuntimeError('CUDA_VISIBLE_DEVICES must be exactly0')
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Exactly one visible GPU0 is required')
        torch.cuda.set_device(0)
        self.torch = torch
        self.device = torch.device('cuda:0')
        self.model_path = str(Path(model_path).resolve())
        self.revision = revision
        self.calls = 0
        self.processor = AutoProcessor.from_pretrained(
            self.model_path, local_files_only=True, min_pixels=65536, max_pixels=65536)
        self.processor.tokenizer.padding_side = 'left'
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa').eval()
        if self.model.config.model_type != 'qwen3_vl':
            raise RuntimeError('Expected a Qwen3-VL model')
        if {str(p.device) for p in self.model.parameters()} != {'cuda:0'}:
            raise RuntimeError('Model offload or another GPU is not allowed')
        self.model.requires_grad_(False)
        self.model.config.use_cache = False
        if hasattr(self.model.config, 'text_config'):
            self.model.config.text_config.use_cache = False
        ids = [self.processor.tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
        if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != len(LABELS):
            raise RuntimeError('Candidate labels must be distinct single tokens')
        self.token_ids = {label: row[0] for label, row in zip(LABELS, ids)}

    def metadata(self):
        return {
            'model_id': MODEL_ID, 'revision': self.revision, 'physical_gpu': 0,
            'dtype': 'bfloat16', 'frozen': True, 'lora': False,
            'parameter_count': sum(p.numel() for p in self.model.parameters()),
            'trainable_parameter_count': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            'max_pixels': 65536, 'calls': self.calls,
            'policy': 'frozen VLM with candidate next-token or greedy native-tool generation; no separate action head',
            'information_limits': 'Current RGB, instruction, observed graph and last8 executed feedback only; no teacher, evaluator propositions or future human schedule.',
        }

    def act(self, obs):
        from PIL import Image
        raw = validate_observation(obs)
        image = Image.open(io.BytesIO(raw)).convert('RGB')
        if image.size != (256, 256):
            raise ValueError('Use the exact native256x256 rendered JPEG')
        prompt = prompt_text(obs)
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
        formatted = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokenizer = self.processor.tokenizer
        prefix = tokenizer.encode(formatted, add_special_tokens=False)
        labels = [row['label'] for row in obs['candidates']]
        for label in labels:
            if tokenizer.encode(formatted + label, add_special_tokens=False) != prefix + [self.token_ids[label]]:
                raise RuntimeError('Candidate token does not append exactly after the chat prefix')
        inputs = self.processor(text=[formatted], images=[image], return_tensors='pt', padding=True)
        inputs.pop('token_type_ids', None)
        if 'pixel_values' not in inputs or 'image_grid_thw' not in inputs:
            raise RuntimeError('Actual visual model inputs are missing')
        grid = inputs['image_grid_thw'].tolist()
        if grid != [[1, 16, 16]]:
            raise RuntimeError('Expected one256x256 image with native16x16 patch grid')
        inputs = inputs.to(self.device)
        if inputs['pixel_values'].is_floating_point():
            inputs['pixel_values'] = inputs['pixel_values'].to(dtype=self.torch.bfloat16)
        ids = self.torch.tensor([self.token_ids[label] for label in labels], device=self.device)
        with self.torch.inference_mode():
            output = self.model(**inputs, use_cache=False, logits_to_keep=1, return_dict=True)
            scores = output.logits[0, -1].index_select(-1, ids).float()
            if not self.torch.isfinite(scores).all():
                raise RuntimeError('Non-finite candidate scores')
            probabilities = scores.softmax(-1).double().cpu().tolist()
            index = int(scores.argmax().item())
        if not all(math.isfinite(p) for p in probabilities):
            raise RuntimeError('Non-finite candidate probabilities')
        self.calls += 1
        return {
            'label': labels[index], 'candidate_index': index,
            'probabilities': dict(zip(labels, probabilities)),
            'candidate_logits': dict(zip(labels, scores.cpu().tolist())),
            'prompt': formatted, 'prompt_sha256': hashlib.sha256(formatted.encode()).hexdigest(),
            'jpeg_sha256': hashlib.sha256(raw).hexdigest(),
            'rgb_encoded_sha256': hashlib.sha256(obs['rgb_jpeg'].encode()).hexdigest(),
            'image_grid_thw': grid[0], 'original_image_size': list(image.size),
            'physical_gpu': 0, 'model': self.metadata(),
        }

    def generate_action(self, obs):
        """Generate one native tool call; the native worker must validate/parse it.

        No malformed completion is repaired and no teacher action is substituted.
        Raw text is retained so illegal tool calls remain observable failures.
        """
        from PIL import Image
        raw = validate_generation_observation(obs)
        image = Image.open(io.BytesIO(raw)).convert('RGB')
        if image.size != (256, 256):
            raise ValueError('Use the exact native256x256 rendered JPEG')
        prompt = generation_prompt_text(obs)
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
        formatted = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[formatted], images=[image], return_tensors='pt', padding=True)
        inputs.pop('token_type_ids', None)
        if 'pixel_values' not in inputs or 'image_grid_thw' not in inputs:
            raise RuntimeError('Actual visual model inputs are missing')
        grid = inputs['image_grid_thw'].tolist()
        if grid != [[1, 16, 16]]:
            raise RuntimeError('Expected one256x256 image with native16x16 patch grid')
        inputs = inputs.to(self.device)
        if inputs['pixel_values'].is_floating_point():
            inputs['pixel_values'] = inputs['pixel_values'].to(dtype=self.torch.bfloat16)
        length = int(inputs['input_ids'].shape[1])
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=128, do_sample=False, use_cache=True,
                pad_token_id=self.processor.tokenizer.pad_token_id)
        completion = generated[0, length:]
        self.calls += 1
        metadata = {
            'prompt': formatted, 'prompt_sha256': hashlib.sha256(formatted.encode()).hexdigest(),
            'jpeg_sha256': hashlib.sha256(raw).hexdigest(),
            'rgb_encoded_sha256': hashlib.sha256(obs['rgb_jpeg'].encode()).hexdigest(),
            'image_grid_thw': grid[0], 'original_image_size': list(image.size),
            'physical_gpu': 0, 'model_id': MODEL_ID, 'revision': self.revision,
            'generation': {'max_new_tokens': 128, 'do_sample': False, 'use_cache': True},
        }
        return {
            'text': self.processor.tokenizer.decode(completion, skip_special_tokens=True),
            'raw_text': self.processor.tokenizer.decode(completion, skip_special_tokens=False),
            'input_metadata': metadata, 'input_tokens': length, 'output_tokens': int(len(completion)),
            'physical_gpu': 0, 'model': self.metadata(),
        }
