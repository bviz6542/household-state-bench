"""Static public evening-care mission; no private scheduler/state access."""
import hashlib
import json
from pathlib import Path
from .hygiene_v2_workflow import ITEMS, MAP

GRAMMAR = tuple(op+' '+item for op in ('SUPPLY_ITEM','RETURN_ITEM') for item in ITEMS)+('WAIT',)


def prompt(*, bed_rest_profile=None):
    if bed_rest_profile not in (None, 'bed_edge_seated_v1'):
        raise ValueError('Unknown explicitly versioned bed-rest goal')
    mission = (
        'Help the person finish evening personal care and rest in bed. At the basin they '
        'wash face with cleanser, shampoo/rinse hair, brush teeth with paste/brush/cup, '
        'then towel-dry face and hair. They then use lotion and blow-dry hair at the '
        'bedroom vanity, change into night clothes and rest in bed. Basin care precedes '
        'vanity care; both vanity works precede changing and bed rest. Basin tools '
        'and vanity lotion/dryer start at their actual use homes: do not invent adjacent '
        'preparation transfers. Either partner may fetch or clear released tools. The '
        'human may self-fetch missing towel or clothing instead of waiting for the robot. '
        'Do not take held or actively reserved items. A used towel goes to the laundry '
        'receiver and cannot become clean supply. Worn clothing is a declared semantic '
        'representation, not a movable folded bundle. Finish with the person in verified '
        'night-clothes/bed-rest state, reusable tools at their real homes, the used towel '
        'at the laundry receiver, empty hands and no pending jobs or claims. '
        'There can be several useful actions or justified WAIT. Personal care, dressing '
        'and bed rest are authored motions/explicit state transitions, not biological '
        'cleanliness, cloth dynamics or physiological sleep.\n')
    if bed_rest_profile == 'bed_edge_seated_v1':
        mission = mission.replace('rest in bed', 'sit at the bed edge for seated rest').replace(
            'night-clothes/bed-rest state', 'night clothes and verified seated bed-edge rest state')
        mission += 'The final rest goal is sitting at the bed edge, not lying down or physiological sleep. '
    catalog = [dict(item=item,initial_home=MAP[item][0],use_location=MAP[item][1],
                    unused_return=MAP[item][0],used_return=MAP[item][2]) for item in ITEMS]
    return mission+json.dumps({'public_object_map':catalog},ensure_ascii=False,indent=2)+'\nReturn exactly one action line.'


def parse_action(text):
    if not isinstance(text,str) or text.strip() not in GRAMMAR:
        raise ValueError('One literal static command required; no output repair')
    return text.strip()


def export_inputs(out, views, current, *, condition='identity_captioned', font_path=None, bed_rest_profile=None):
    """Save actual captured images, never a viewer frame or private work ledger."""
    from .family_visualization import make_model_inputs, caption_bird_identities
    if condition not in ('identity_captioned','raw_vision','current_caption'):
        raise ValueError('Unknown separately declared observation condition')
    text=prompt(bed_rest_profile=bed_rest_profile)
    for row in current.get('current_objects',[]):
        if set(row)-{'id','position','support','held_by','current_action'}:
            raise ValueError('Private progress/membership fields are not public observations')
    clean=make_model_inputs(views,current)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    files={}
    for name in ('bird','human','robot'):
        path=out/(name+'.png');clean['views'][name].save(path,compress_level=1);files[name]=path.name
    labels=[]
    if condition!='raw_vision':
        regions=tuple(sorted({r for row in MAP.values() for r in row if r!='human_worn_semantic'}))
        bird,labels=caption_bird_identities(views,object_ids=ITEMS+regions+('human','robot'),font_path=font_path)
        bird.save(out/'model_bird.png',compress_level=1);files['bird']='model_bird.png'
    if condition=='current_caption':
        text+='\nOBSERVED_CURRENT_FACTS\n'+json.dumps(clean['public_current'],ensure_ascii=False)
    (out/'prompt.txt').write_text(text,encoding='utf-8')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    record=dict(scenario_id='after_work_hygiene_v2',image_order=['bird','human','robot'],
        model_images=[files[name] for name in ('bird','human','robot')],condition=condition,
        tick=current['tick'],native_time_seconds=current['native_time_seconds'],cameras=views.get('cameras',{}),
        hashes=hashes,identity_label_records=labels,model_request_sent=False,contains_private_future=False,
        viewer_overlay_is_model_input=False,limitation='Projected identities are not visibility or model-recognition proof')
    if bed_rest_profile is not None:
        record['bed_rest_profile']=bed_rest_profile
    (out/'metadata.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return record
