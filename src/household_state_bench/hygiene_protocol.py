"""Task-owned static prompt and three-current-image exporter; no model calls."""
import hashlib
import json
from pathlib import Path
from .hygiene_workflow import ITEMS, MAP, WORKS

GRAMMAR = ('SUPPLY_ITEM <item_id>', 'RETURN_ITEM <item_id>', 'WAIT')
SUPPORT_CATALOG = {
 'care_storage_oral_shelf':'Open bathroom bench oral-tool source region',
 'care_storage_face_shelf':'Open bathroom bench face-cleanser source region',
 'basin_cup_home':'Original/final cup resting region beside basin',
 'bedroom_linen_home':'Clean towel source on open bedroom table',
 'bedroom_care_home':'Moisturizer original/final home on open bedroom table',
 'brush_rest_home':'Supported brush rest region on fixed brush_rest fixture',
 'oral_prep_stage':'Released toothpaste preparation region on basin worktop',
 'rinse_cup_stage':'Human-reachable rinse-cup work region',
 'cleanser_stage':'Human-reachable supported cleanser region',
 'clean_towel_stage':'Human-reachable unused-towel work region',
 'used_towel_stage':'Released used-towel work region; may share physical position with clean stage',
 'moisturizer_stage':'Human-reachable supported moisturizer region',
 'used_towel_receiver':'Final released used-towel region in fixed receiver fixture',
}


def public_catalog():
    return [dict(item_id=i, initial_source=MAP[i][0], supply_target=MAP[i][1],
                 unused_return=MAP[i][2], acknowledged_used_return=MAP[i][3], final_support=MAP[i][3]) for i in ITEMS]


def prompt():
    mission = ('After arriving home the person brushes teeth, washes face, dries face and applies moisturizer. '
               'WashFace precedes DryFace, which precedes Moisturize; BrushTeeth is independent. '
               'Supply the named released tools to their listed reachable targets and return unclaimed tools using the map. '
               'Toothbrush supply must physically release the same brush onto brush_rest_home; a human may instead fetch it. '
               'The human holds only one object: paste dispensing while brush rests, release paste, use/release brush, then use/release cup. '
               'An unused towel returns to bedroom_linen_home. A used towel can go to used_towel_receiver only after actual '
               'DryFace motion and same-ID supported release at used_towel_stage; returning a towel never performs drying. '
               'Do not take held or actively reserved tools. Completed dispensing can free a released bottle while hands apply product. '
               'Finish all four works and final supports, both actors empty handed, with no pending work. '
               'Choose one action from current images and actual feedback. There may be several useful alternatives. '
               'These are authored gesture-level care actions, not fluid/contact/medical simulation.\n')
    return mission + json.dumps(dict(object_support_map=public_catalog(), support_catalog=SUPPORT_CATALOG,
                                    item_ids=ITEMS, full_static_grammar=GRAMMAR),
                                indent=2) + '\nReturn exactly one action line.'


def parse_action(text):
    if not isinstance(text, str) or '\n' in text.strip():
        raise ValueError('One action line required')
    words = text.strip().split()
    if words == ['WAIT']:
        return 'WAIT', None
    if len(words) == 2 and words[0] in ('SUPPLY_ITEM', 'RETURN_ITEM') and words[1] in ITEMS:
        return tuple(words)
    raise ValueError('Action outside full static grammar')


def export_inputs(out, views, current, *, condition='identity_captioned', font_path=None):
    from .family_visualization import make_model_inputs, caption_bird_identities
    if condition not in ('identity_captioned', 'raw_vision', 'current_caption'):
        raise ValueError('Unknown observation condition')
    for row in current.get('current_objects',[]):
        if set(row)-{'id','position','support','held_by','current_action'}:
            raise ValueError('Hygiene public objects exclude private/membership/name fields')
    # Generic whitelist rejects nested private policy/GT/flags. Free-text truth remains the adapter's responsibility.
    clean = make_model_inputs(views, current)
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    raw = clean['views']; files = {}
    for name in ('bird', 'human', 'robot'):
        path = out/(name+'.png'); raw[name].save(path,compress_level=1); files[name] = path.name
    label_records=[]
    if condition != 'raw_vision':
        labelled, label_records = caption_bird_identities(views,
            object_ids=ITEMS+tuple(SUPPORT_CATALOG)+('human','robot'), font_path=font_path)
        labelled.save(out/'model_bird.png',compress_level=1); files['bird'] = 'model_bird.png'
    text = prompt()
    if condition == 'current_caption':
        facts = {k:v for k,v in clean['public_current'].items() if k in
                 ('tick','native_time_seconds','robot_action','human_action','captions','current_objects','ack_id')}
        text += '\nOBSERVED_CURRENT_FACTS\n'+json.dumps(facts,ensure_ascii=False)
    (out/'prompt.txt').write_text(text,encoding='utf-8')
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    metadata = dict(scenario_id='after_work_hygiene_v1', image_order=['bird','human','robot'],
                    model_images=[files[k] for k in ('bird','human','robot')], condition=condition,
                    tick=current['tick'], native_time_seconds=current['native_time_seconds'],
                    cameras=views.get('cameras',{}), hashes=hashes, identity_label_records=label_records, model_request_sent=False,
                    contains_private_future=False, viewer_overlay_is_model_input=False,
                    limitation='Identity projection alone is not an occlusion/visibility proof.')
    (out/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return metadata
