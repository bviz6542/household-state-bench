"""Completion-only free-form Qwen3-VL LoRA, separate from frozen evaluations.

No training data, model, simulator or GPU is loaded by importing this module.
The CPU helpers check token boundaries; they do not establish GPU correctness.
Rollout sampling and tokenwise rescoring use full-vocabulary distributions at
identical observed prefixes, without action-label masks or text retokenization.
"""
import base64
import binascii
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re


MODEL_ID = 'Qwen/Qwen3-VL-8B-Instruct'
REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
SCHEMA = 'qwen3_vl_freeform_completion_lora_v1'
EXPECTED_TRAINABLE_PARAMETERS = 15335424
ROBOT_TOOLS = ('Rearrange', 'Navigate', 'Explore', 'Pick', 'Place', 'Open', 'Close', 'Wait', 'Done')
HUMAN_ONLY_TOOLS = ('Clean', 'Fill', 'Pour', 'PowerOn', 'PowerOff')
OBS_KEYS = {'instruction', 'world_description', 'rgb_jpeg', 'tools', 'feedback'}
FEEDBACK_KEYS = {'skill', 'argument', 'response', 'duration'}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def validate_observation(obs):
    if not isinstance(obs, dict) or set(obs) != OBS_KEYS:
        raise ValueError('Only instruction, current world_description/RGB/tools and past feedback are accepted')
    for name in ('instruction', 'world_description', 'tools', 'rgb_jpeg'):
        if not isinstance(obs[name], str) or not obs[name].strip():
            raise ValueError('Expected nonempty '+name)
    if not isinstance(obs['feedback'], list):
        raise ValueError('feedback must contain past execution only')
    for row in obs['feedback']:
        if not isinstance(row, dict) or set(row) != FEEDBACK_KEYS:
            raise ValueError('Unexpected feedback field; hidden partner/evaluator information is forbidden')
        if not isinstance(row['skill'], str) or not row['skill']:
            raise ValueError('Invalid observed past skill')
        if row['argument'] is not None and not isinstance(row['argument'], str):
            raise ValueError('Invalid observed past argument')
        if not isinstance(row['response'], str) or type(row['duration']) is not int or row['duration'] < 0:
            raise ValueError('Invalid observed past response/duration')
    try:
        image = base64.b64decode(obs['rgb_jpeg'], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('Invalid current RGB encoding') from exc
    if not image:
        raise ValueError('Empty current RGB image')
    return image


def prompt_text(obs):
    validate_observation(obs)
    visible = {'task_instruction': obs['instruction'], 'current_world_description': obs['world_description'],
               'robot_tool_descriptions': obs['tools'], 'past_execution_feedback': obs['feedback'][-8:]}
    return (
        'You control Agent_0, the robot, collaborating with a human in a 3D house. '
        'Use the current image, observed world, task instruction and past execution feedback. '
        'Choose one useful next robot action, respecting ordering and current human activity. '
        'The supported robot motor tools are '+', '.join(ROBOT_TOOLS)+'. '
        'Use a motor tool only when it is supported by the supplied robot tool descriptions; '
        'Wait and Done are also available. Open and Close operate articulated furniture. '
        'The robot cannot '+', '.join(HUMAN_ONLY_TOOLS)+'. Never assign actions to Agent_1. '
        'Use exact entity names from the observed world and the documented tool arguments. '
        'Reply with exactly one line: Agent_0_Action: Tool[arguments]. '
        'Use Wait[] to let native time and the partner continue; use Done[] only when the task is complete. '
        'For an unconstrained placement use Rearrange[object, on, destination, None, None]. '
        'Do not include explanations, markdown, or a Thought section.\n'
        + json.dumps(visible, ensure_ascii=False, separators=(',', ':')))


def validate_target_text(text):
    if not isinstance(text, str) or not text or '\n' in text or '\r' in text:
        raise ValueError('SFT target must be one nonempty robot tool call')
    match = re.fullmatch(r'Agent_0_Action:\s*([A-Za-z0-9_]+)\[(.*)\]\.?', text)
    if not match or match.group(1) not in ROBOT_TOOLS:
        raise ValueError('SFT target must use the supported robot motor interface')
    return text


def _rows(value):
    return value.tolist() if hasattr(value, 'tolist') else [list(x) for x in value]


def unpadded_rows(ids, attention):
    ids, attention = _rows(ids), _rows(attention)
    if len(ids) != len(attention):
        raise ValueError('Token/attention batch sizes differ')
    result = []
    for row, mask in zip(ids, attention):
        if len(row) != len(mask) or not all(x in (0, 1) for x in mask):
            raise ValueError('Malformed token attention mask')
        kept = [int(token) for token, keep in zip(row, mask) if keep]
        if not kept:
            raise ValueError('Empty prompt or completion sequence')
        result.append(kept)
    return result


def completion_labels(prompt_ids, full_ids, attention, completion_ids):
    """Return labels with every prompt/image/padding position set to -100."""
    if not prompt_ids or not completion_ids or len(full_ids) != len(attention):
        raise ValueError('Empty or mismatched completion contract')
    if not all(x in (0, 1) for x in attention):
        raise ValueError('Attention flags must be binary')
    actual = [int(x) for x, keep in zip(full_ids, attention) if keep]
    if actual != list(prompt_ids)+list(completion_ids):
        raise ValueError('Processor changed the expanded prompt/completion token boundary')
    labels, index = [], 0
    for token, keep in zip(full_ids, attention):
        labels.append(int(token) if keep and index >= len(prompt_ids) else -100)
        index += int(keep)
    if [x for x in labels if x != -100] != list(completion_ids):
        raise ValueError('Completion-only token mask is inconsistent')
    return labels


def processor_completion_contract(processor, prompts, images, targets, *, return_tensors=None):
    """CPU-testable exact text-token and expanded image-token boundary checks.

    Fake processors may exercise this unit contract. Actual Qwen processing and
    model behavior require separate real-processor/native/GPU validation.
    """
    if not prompts or not len(prompts) == len(images) == len(targets):
        raise ValueError('Expected matching nonempty prompt/image/target batches')
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token
    if not isinstance(eos, str) or tokenizer.eos_token_id is None:
        raise ValueError('An explicit assistant EOS token is required')
    suffixes, expected = [], []
    for prompt, target in zip(prompts, targets):
        validate_target_text(target)
        if any(token and token in target for token in tokenizer.all_special_tokens):
            raise ValueError('SFT text may not inject image/user/control special tokens')
        suffix = target+eos; prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
        completion = tokenizer.encode(suffix, add_special_tokens=False)
        if tokenizer.encode(prompt+suffix, add_special_tokens=False) != prefix_ids+completion:
            raise ValueError('Tokenizer merged across the assistant completion boundary')
        if not completion or completion[-1] != tokenizer.eos_token_id:
            raise ValueError('SFT target must end with exactly the declared assistant EOS')
        suffixes.append(suffix); expected.append(completion)
    prefix = processor(text=prompts, images=images, padding=True, return_tensors=return_tensors)
    full = processor(text=[p+s for p, s in zip(prompts, suffixes)], images=images,
                     padding=True, return_tensors=return_tensors)
    for encoded in (prefix, full):
        if 'pixel_values' not in encoded or _rows(encoded['image_grid_thw']) != [[1, 16, 16]]*len(prompts):
            raise ValueError('Expected one actual 256x256 visual input per prompt')
    prefixes = unpadded_rows(prefix['input_ids'], prefix['attention_mask'])
    full_ids, masks = _rows(full['input_ids']), _rows(full['attention_mask'])
    labels = [completion_labels(p, row, mask, c) for p, row, mask, c in zip(prefixes, full_ids, masks, expected)]
    return full, labels, [{'prompt_token_ids': p, 'completion_token_ids': c,
                           'completion_tokens': len(c)} for p, c in zip(prefixes, expected)]


class QwenFreeformLoRAPolicy:
    def __init__(self, model_path, revision=REVISION, *, lora=True, rank=16, gradient_checkpointing=True):
        if revision != REVISION or os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or rank != 16:
            raise RuntimeError('Use the pinned Qwen3-VL model, rank16, and physical GPU0 only')
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Exactly one visible GPU0 is required')
        self.torch = torch; self.device = torch.device('cuda:0'); torch.cuda.set_device(0)
        self.model_path = str(Path(model_path).resolve()); self.revision = revision
        self.gradient_checkpointing = bool(gradient_checkpointing); self.lora_targets = []
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True,
                                                       min_pixels=65536, max_pixels=65536)
        self.processor.tokenizer.padding_side = 'left'
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa').eval()
        if self.model.config.model_type != 'qwen3_vl' or {str(p.device) for p in self.model.parameters()} != {'cuda:0'}:
            raise RuntimeError('Expected complete Qwen3-VL BF16 loading on GPU0 without offload')
        self.model.requires_grad_(False); self.model.config.use_cache = False
        if hasattr(self.model.config, 'text_config'):
            self.model.config.text_config.use_cache = False
        self.eos_token_ids = sorted(set([int(self.processor.tokenizer.eos_token_id)]+self._generation_eos()))
        if lora:
            self.enable_lora()

    def _generation_eos(self):
        value = self.model.generation_config.eos_token_id
        return [] if value is None else [int(x) for x in value] if isinstance(value, (list, tuple)) else [int(value)]

    def _mode(self, training):
        self.model.train(training)
        for module in self.model.modules():
            if isinstance(module, self.torch.nn.Dropout):
                module.eval()

    def enable_lora(self):
        if self.lora_targets:
            raise RuntimeError('An adapter is already attached')
        from peft import LoraConfig, get_peft_model
        suffixes = tuple('.self_attn.'+x for x in ('q_proj', 'k_proj', 'v_proj', 'o_proj'))
        targets = [name for name, _ in self.model.named_modules()
                   if '.language_model.' in name and name.endswith(suffixes)
                   and 'visual' not in name and 'vision' not in name]
        if not targets:
            raise RuntimeError('Language attention LoRA targets were not found')
        self.model = get_peft_model(self.model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
            target_modules=targets, bias='none', task_type='CAUSAL_LM'))
        self.lora_targets = targets; self._configure_training()

    def _configure_training(self):
        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        if (sum(p.numel() for _, p in trainable) != EXPECTED_TRAINABLE_PARAMETERS
                or any('lora_' not in n or 'vision' in n or 'visual' in n for n, _ in trainable)):
            raise RuntimeError('Expected exactly 15,335,424 trainable language-LoRA parameters')
        if self.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            self.model.enable_input_require_grads()
        self._mode(True)

    def _formatted(self, observations):
        from PIL import Image
        prompts, images, metadata = [], [], []
        for obs in observations:
            raw = validate_observation(obs); image = Image.open(io.BytesIO(raw)); image.load()
            if image.size != (256, 256) or image.format != 'JPEG':
                raise ValueError('Use the actual native 256x256 JPEG')
            image = image.convert('RGB')
            text = prompt_text(obs)
            formatted = self.processor.apply_chat_template(
                [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}],
                tokenize=False, add_generation_prompt=True)
            prompts.append(formatted); images.append(image)
            metadata.append({'schema': SCHEMA, 'prompt': formatted, 'prompt_sha256': digest(formatted.encode()),
                             'jpeg_sha256': digest(raw), 'rgb_encoded_sha256': digest(obs['rgb_jpeg'].encode()),
                             'original_image_size': [256, 256], 'image_grid_thw': [1, 16, 16]})
        if not prompts:
            raise ValueError('Empty observation batch')
        return prompts, images, metadata

    def _device_inputs(self, inputs):
        inputs.pop('token_type_ids', None)
        inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        if 'pixel_values' not in inputs:
            raise RuntimeError('Actual visual inputs are missing')
        inputs['pixel_values'] = inputs['pixel_values'].to(dtype=self.torch.bfloat16)
        return inputs

    def prepare_sft_batch(self, observations, completion_texts):
        prompts, images, metadata = self._formatted(observations)
        inputs, labels, contracts = processor_completion_contract(
            self.processor, prompts, images, completion_texts, return_tensors='pt')
        inputs = self._device_inputs(inputs)
        inputs['labels'] = self.torch.tensor(labels, dtype=self.torch.long, device=self.device)
        for row, contract in zip(metadata, contracts):
            row.update(contract)
        return inputs, metadata

    def _prefixes(self, observations):
        prompts, images, metadata = self._formatted(observations)
        inputs = self.processor(text=prompts, images=images, padding=True, return_tensors='pt')
        if _rows(inputs['image_grid_thw']) != [[1, 16, 16]]*len(observations):
            raise RuntimeError('Unexpected visual patch grid')
        rows = unpadded_rows(inputs['input_ids'], inputs['attention_mask'])
        for meta, row in zip(metadata, rows):
            meta['prompt_token_ids'] = row
        return self._device_inputs(inputs), metadata

    def _exact_inputs(self, prefix, token_rows):
        torch = self.torch
        original = unpadded_rows(prefix['input_ids'], prefix['attention_mask'])
        if len(original) != len(token_rows):
            raise ValueError('Expected one exact completion token list per observation')
        vocab = int(self.model.config.text_config.vocab_size)
        for tokens in token_rows:
            if any(type(x) is not int or not 0 <= x < vocab for x in tokens):
                raise ValueError('Completion IDs must be exact integer model vocabulary IDs')
        sequences = [p+list(c) for p, c in zip(original, token_rows)]
        width = max(map(len, sequences)); pad = int(self.processor.tokenizer.pad_token_id)
        ids = [[pad]*(width-len(row))+row for row in sequences]
        attention = [[0]*(width-len(row))+[1]*len(row) for row in sequences]
        result = dict(prefix)
        result['input_ids'] = torch.tensor(ids, dtype=torch.long, device=self.device)
        result['attention_mask'] = torch.tensor(attention, dtype=torch.long, device=self.device)
        if 'mm_token_type_ids' in prefix:
            source = unpadded_rows(prefix['mm_token_type_ids'], prefix['attention_mask'])
            extended = [p+[0]*len(c) for p, c in zip(source, token_rows)]
            result['mm_token_type_ids'] = torch.tensor([[0]*(width-len(row))+row for row in extended],
                                                       dtype=torch.long, device=self.device)
        return result

    def sft_loss(self, observations, completion_texts):
        if not self.lora_targets:
            raise RuntimeError('Attach the new free-form language LoRA before SFT')
        self._mode(True)
        inputs, metadata = self.prepare_sft_batch(observations, completion_texts)
        labels = inputs.pop('labels')
        count = sum(x['completion_tokens'] for x in metadata)
        maximum = max(x['completion_tokens'] for x in metadata)
        if labels.shape[1] <= maximum or bool((labels[:, :-maximum] != -100).any()):
            raise RuntimeError('Supervised positions must lie in the right-aligned completion suffix')
        # Predict target positions T-M..T-1 from logits T-M-1..T-2. The last
        # returned logit is unused; no full-prompt vocabulary projection needed.
        output = self.model(**inputs, use_cache=False, logits_to_keep=maximum+1, return_dict=True)
        if tuple(output.logits.shape[:2]) != (len(observations), maximum+1):
            raise RuntimeError('Unexpected teacher-forcing vocabulary projection positions')
        targets = labels[:, -maximum:]
        if int((targets != -100).sum().item()) != count:
            raise RuntimeError('Completion token count disagrees with its loss mask')
        loss = self.torch.nn.functional.cross_entropy(
            output.logits[:, :-1].float().reshape(-1, output.logits.shape[-1]),
            targets.reshape(-1), ignore_index=-100, reduction='sum')/count
        if not self.torch.isfinite(loss):
            raise RuntimeError('Non-finite completion-only SFT loss')
        return {'loss': loss, 'completion_tokens': count, 'input_metadata': metadata}

    def score_completions(self, observations, completion_token_ids, *, temperature=1., grad=False):
        """Tokenwise exact-prefix scoring; never decode and retokenize a rollout.

        This intentionally recomputes full prefixes without a KV cache. It is a
        correctness interface for future PPO, not an optimized rollout engine.
        EOS and malformed native calls remain scored as actually generated.
        """
        if not math.isfinite(temperature) or temperature <= 0 or not completion_token_ids:
            raise ValueError('Positive temperature and nonempty exact completion batch required')
        if any(not row for row in completion_token_ids):
            raise ValueError('An empty completion has no policy token probability')
        if len(observations) != len(completion_token_ids):
            raise ValueError('Mismatched observation/completion batch')
        if any(any(token in self.eos_token_ids for token in row[:-1]) for row in completion_token_ids):
            raise ValueError('A sampled completion cannot continue after its first EOS')
        if grad and not self.lora_targets:
            raise RuntimeError('Gradient scoring requires the free-form adapter')
        was_training = self.model.training; self._mode(bool(grad))
        rows, metas = [], []
        manager = self.torch.enable_grad() if grad else self.torch.no_grad()
        try:
            with manager:
                for obs, tokens in zip(observations, completion_token_ids):
                    prefix, metadata = self._prefixes([obs]); scores = []
                    self._exact_inputs(prefix, [tokens])  # Validate every ID before any scoring.
                    for i, target in enumerate(tokens):
                        inputs = self._exact_inputs(prefix, [tokens[:i]])
                        logits = self.model(**inputs, use_cache=False, logits_to_keep=1, return_dict=True).logits[0, -1]
                        logp = self.torch.log_softmax(logits.double()/float(temperature), dim=-1)
                        scores.append(logp[target])
                    row = self.torch.stack(scores)
                    if not self.torch.isfinite(row).all():
                        raise RuntimeError('Non-finite exact completion log probabilities')
                    rows.append(row); metadata[0].update(completion_token_ids=list(tokens), temperature=float(temperature))
                    metas.append(metadata[0])
            if len(rows) != len(observations) or len(rows) != len(completion_token_ids):
                raise ValueError('Mismatched observation/completion batch')
            return {'token_logprobs': rows, 'sequence_logprobs': self.torch.stack([x.sum() for x in rows]),
                    'input_metadata': metas}
        finally:
            self._mode(was_training)

    def generate_action(self, obs, *, max_new_tokens=128, sample=False, temperature=1., seed=None):
        """Unmasked full-vocabulary autoregression with exact sampled IDs/logps."""
        if not 1 <= max_new_tokens <= 256 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Bounded generation and positive finite temperature required')
        if sample and type(seed) is not int:
            raise ValueError('Sampled rollouts require an explicit reproducible RNG seed')
        torch = self.torch; was_training = self.model.training; self._mode(False)
        generator = None
        if sample:
            generator = torch.Generator(device=self.device); generator.manual_seed(seed)
        tokens, logps = [], []
        try:
            with torch.no_grad():
                prefix, metadata = self._prefixes([obs])
                for _ in range(max_new_tokens):
                    inputs = self._exact_inputs(prefix, [tokens])
                    logits = self.model(**inputs, use_cache=False, logits_to_keep=1, return_dict=True).logits[0, -1]
                    logp = torch.log_softmax(logits.double()/float(temperature), dim=-1)
                    if not torch.isfinite(logp).all():
                        raise RuntimeError('Non-finite autoregressive token probabilities')
                    token = int(torch.multinomial(logp.exp(), 1, generator=generator).item()) if sample else int(logp.argmax().item())
                    tokens.append(token); logps.append(float(logp[token].item()))
                    if token in self.eos_token_ids:
                        break
            tokenizer = self.processor.tokenizer
            metadata[0].update(completion_token_ids=tokens, temperature=float(temperature),
                               policy_distribution='full-vocabulary float64 softmax; no top-k/top-p/action mask; no KV cache',
                               selection='categorical_sample' if sample else 'greedy_argmax',
                               ppo_eligible=bool(sample),
                               sample=bool(sample), rng_seed=seed, eos_token_ids=self.eos_token_ids)
            return {'text': tokenizer.decode(tokens, skip_special_tokens=True),
                    'raw_text': tokenizer.decode(tokens, skip_special_tokens=False),
                    'completion_token_ids': tokens, 'token_logprobs': logps,
                    'behavior_logprobs': logps if sample else None,
                    'sequence_logprob': sum(logps), 'input_metadata': metadata[0],
                    'stopped_on_eos': tokens[-1] in self.eos_token_ids,
                    'output_tokens': len(tokens), 'model': self.metadata()}
        finally:
            self._mode(was_training)

    def metadata(self):
        return {'schema': SCHEMA, 'model_id': MODEL_ID, 'revision': self.revision, 'physical_gpu': 0,
                'dtype': 'bfloat16', 'policy': 'free-form native tool completion; no action-label head',
                'vision_frozen': True, 'lora_rank': 16, 'lora_targets': self.lora_targets,
                'trainable_parameter_count': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                'robot_tools': list(ROBOT_TOOLS), 'human_only_tools': list(HUMAN_ONLY_TOOLS),
                'loss': 'Causal completion tokens plus assistant EOS only; image/user/padding labels are -100',
                'rollout_scoring': 'Exact completion IDs and full-prefix float64 token log probabilities',
                'information_limits': 'Current RGB, instruction, observed graph, robot tools, last8 executed feedback only',
                'gradient_checkpointing': self.gradient_checkpointing}

    def save_adapter(self, path):
        if not self.lora_targets:
            raise RuntimeError('No free-form adapter is attached')
        path = Path(path); self.model.save_pretrained(path, safe_serialization=True)
        (path/'freeform_policy_metadata.json').write_text(json.dumps(self.metadata(), indent=2), encoding='utf-8')

    def load_adapter(self, path, *, is_trainable=True):
        if self.lora_targets:
            raise RuntimeError('Load adapters into a fresh lora=False base instance')
        path = Path(path); contract = json.loads((path/'freeform_policy_metadata.json').read_text())
        if (contract.get('schema') != SCHEMA or contract.get('model_id') != MODEL_ID
                or contract.get('revision') != self.revision or contract.get('lora_rank') != 16
                or contract.get('robot_tools') != list(ROBOT_TOOLS)):
            raise RuntimeError('Free-form adapter contract mismatch; five-glass/action-label adapters are forbidden')
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.model, path, is_trainable=is_trainable)
        self.lora_targets = list(contract['lora_targets'])
        if is_trainable:
            self._configure_training()
        else:
            self._mode(False)
