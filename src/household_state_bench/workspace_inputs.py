"""Workspace-only three-image sample exporter. Never calls a model.

Family camera/caption primitives are reused; family prompts and IDs are not.
"""
from pathlib import Path
import hashlib
import json


def export_input(repo, out, views, public_current, condition='identity_captioned', provenance=None):
    from .family_visualization import make_model_inputs, caption_bird_identities
    protocol_path=Path(repo)/'benchmark/scenarios/workspace_relocation_v2/inference_protocol.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    if condition not in ('identity_captioned','raw_vision'):
        raise ValueError('Only frozen raw/identity conditions are implemented')
    # Text is generated from the static protocol, never arbitrary public caption
    # strings, timers, current progress or the private scheduler.
    packet=make_model_inputs(views,public_current)
    frames=packet['views'];out=Path(out);out.mkdir(parents=True,exist_ok=False)
    selected=[];raw=[]
    for name in ('bird','human','robot'):
        p=out/(name+'.png');frames[name].save(p,format='PNG')
        raw.append(dict(view=name,path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    selected=[dict(r)for r in raw]
    labels=[]
    if condition=='identity_captioned':
        image,labels=caption_bird_identities(views,object_ids=protocol['object_ids'])
        p=out/'model_bird.png';image.save(p,format='PNG')
        selected[0].update(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    prompt=protocol['neutral_prompt']+'\nIMAGE CONDITION: '+condition+'; images ordered bird, human, robot.\n'
    (out/'prompt.txt').write_text(prompt,encoding='utf-8')
    metadata=dict(schema='workspace_three_view_input_v2',status='SAMPLE_ONLY_NO_MODEL_REQUEST',
        condition=condition,tick=public_current['tick'],native_time_seconds=public_current['native_time_seconds'],
        frame_id=public_current.get('frame_id'),ack_id=public_current.get('ack_id'),
        image_order=['bird','human','robot'],raw_images=raw,model_images=selected,identity_captions=labels,
        protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        prompt_sha256=hashlib.sha256((out/'prompt.txt').read_bytes()).hexdigest(),
        current_camera_provenance=provenance,model_request_sent=False,private_policy_supplied=False,
        progress_flags_supplied=False,caption_occlusion_visibility_verified=False,
        limitation='Identity projection proves native ID projection, not unobstructed image visibility.')
    (out/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return metadata
