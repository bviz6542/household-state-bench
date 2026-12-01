"""Four saved-frame physical-surface questions; no task policy or model startup.

Only the three original selected PNGs and one fixed question enter the payload.
Source metadata, source names, ACKs and assistant references are operator-only.
"""
import base64
import io
import json
from pathlib import Path

from .dinner_qwen_policy import MODEL_ID, MODEL_REVISION, SERVED_MODEL, digest

SURFACE_LABELS = ('PIECES_VISIBLE', 'SMOOTH_SURFACE', 'NOT_VISIBLE', 'UNKNOWN')
PHYSICAL_QUESTION = (
    'Examine the pot contents in the right stove pane of Image 1. '
    'Return exactly one label: PIECES_VISIBLE, SMOOTH_SURFACE, NOT_VISIBLE, or UNKNOWN.\n'
    'PIECES_VISIBLE: distinct coloured pieces are visible protruding from or on the orange surface.\n'
    'SMOOTH_SURFACE: the pot contents show a smooth orange surface with no distinct visible coloured pieces.\n'
    'NOT_VISIBLE: the pot contents cannot be seen.\n'
    'UNKNOWN: the image does not support a confident distinction.\n'
    'Return only the label, with no explanation or formatting.'
)


def parse_surface(raw):
    """Trim outer whitespace only; never remove fences or repair a response."""
    if not isinstance(raw, str) or raw.strip() not in SURFACE_LABELS:
        raise ValueError('FORMAT_ERROR: expected exactly one declared surface label')
    return raw.strip()


def build_probe_request(case_dir, question=PHYSICAL_QUESTION, served_model=SERVED_MODEL, max_tokens=32):
    from PIL import Image
    if question != PHYSICAL_QUESTION or served_model != SERVED_MODEL or type(max_tokens) is not int or max_tokens != 32:
        raise ValueError('Use the same frozen physical question, pinned model and 32-token decoding')
    sample = Path(case_dir)
    metadata_raw = (sample/'metadata.json').read_bytes()
    metadata = json.loads(metadata_raw.decode('utf-8'))
    if (metadata.get('schema') != 'dinner_model_input_sample_v2'
            or metadata.get('scenario_id') != 'dinner_preparation_v4'
            or metadata.get('protocol_version') != 'v2'
            or metadata.get('condition') != 'identity_captioned'
            or metadata.get('native_source_count') != 4
            or metadata.get('viewer_progress_in_model_inputs') is not False
            or metadata.get('future_human_plan_included') is not False
            or metadata.get('model_image_order') != ['bird', 'human', 'robot']):
        raise ValueError('Original Dinner v2 three-image source metadata required')
    composition = metadata.get('composition', {})
    if (composition.get('schema') != 'dinner_overview_stove_composite_v2'
            or composition.get('canvas_size') != [1200, 800]
            or composition.get('single_projection') is not False
            or [(r.get('source_view'), r.get('destination_rect')) for r in composition.get('panes', [])]
            != [('bird', [0, 175, 600, 450]), ('stove', [600, 100, 600, 600])]):
        raise ValueError('The fixed right-stove/left-overview composite source is required')
    rows = metadata.get('model_images', [])
    if len(rows) != 3:
        raise ValueError('Exactly three original selected images required')
    content, images = [], []
    for view, name, row in zip(('bird', 'human', 'robot'), ('model_bird.png', 'human.png', 'robot.png'), rows):
        if row.get('view') != view or row.get('path') != name or row.get('tick') != metadata.get('tick'):
            raise ValueError('Original selected image order/path/tick mismatch')
        raw = (sample/name).read_bytes()
        if not raw.startswith(b'\x89PNG\r\n\x1a\n') or digest(raw) != row.get('sha256') or len(raw) > 16*1024**2:
            raise ValueError('Original selected PNG hash mismatch')
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if (image.mode != 'RGB' or not 64 <= image.width <= 2400 or not 64 <= image.height <= 2400
                    or view == 'bird' and image.size != (1200, 800)):
                raise ValueError('Original RGB source dimensions mismatch')
            size = [image.width, image.height]
        content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode('ascii'))))
        images.append(dict(view=view, path=name, sha256=digest(raw), size=size))
    content.append(dict(type='text', text=question))
    payload = dict(model=served_model, messages=[dict(role='user', content=content)],
        temperature=0, top_p=1, repetition_penalty=1, max_tokens=32, return_token_ids=True,
        chat_template_kwargs=dict(enable_thinking=False))
    binding = dict(metadata_sha256=digest(metadata_raw), model_images=images,
        question_sha256=digest(question.encode('utf-8')), image_count=3,
        source_sample_schema=metadata['schema'], model=MODEL_ID, revision=MODEL_REVISION,
        source_metadata_is_model_text=False, own_ack_or_original_prompt_included=False,
        assistant_reference_included=False)
    return payload, binding
