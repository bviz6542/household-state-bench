"""Compile the authored household scenarios from original in-house object transforms."""
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'scenarios/household-long'
TRAIN_SHA = '93c0c956828296adc4998fe34c2ce0ac8a4fe199d4a9dbe840068a685771f69e'
SCENE = '102817140'
# Each destination accepts every native furniture member matching its semantic description.
DESTINATIONS = {
    'entry_bench': ('the entryway bench', '현관 벤치', 'entryway_', 'bench'),
    'living_46': ('the living-room table labeled table_46', '거실 탁자 table_46', 'living_room_', 'table_46'),
    'living_10': ('the living-room table labeled table_10', '거실 탁자 table_10', 'living_room_', 'table_10'),
    'living_table': ('a living-room table', '거실 탁자', 'living_room_', 'table'),
    'kitchen_counter': ('a kitchen counter', '주방 조리대', 'kitchen_', 'counter'),
    'living_stand': ('the living-room stand', '거실 스탠드', 'living_room_', 'stand'),
    'bedroom_table': ('a bedroom table', '침실 탁자', 'bedroom_', 'table'),
    'bedroom_bed': ('a bedroom bed', '침실 침대', 'bedroom_', 'bed'),
    'hall_table': ('the hallway table', '복도 탁자', 'hallway_', 'table'),
    'living_couch': ('the living-room couch', '거실 소파', 'living_room_', 'couch'),
    'bathroom_table': ('a bathroom table', '욕실 탁자', 'bathroom_', 'table'),
    'living_shelf': ('the living-room shelves', '거실 선반', 'living_room_', 'shelves'),
}
OBJECT_KO = {'backpack': '배낭', 'handbag': '핸드백', 'glass': '유리잔', 'shoe': '신발', 'bowl': '그릇',
             'tray': '쟁반', 'plate': '접시', 'spicemill': '향신료 분쇄기', 'monitor_stand': '모니터 받침대',
             'phone_stand': '휴대전화 받침대', 'multiport_hub': '멀티포트 허브', 'laptop_stand': '노트북 받침대',
             'book': '책', 'cushion': '쿠션', 'vase': '꽃병', 'gaming_console': '게임기',
             'soap_dispenser': '비누 디스펜서', 'sponge': '스펀지', 'picture_frame': '사진 액자',
             'candle_holder': '촛대'}


def main():
    raw = (ROOT/'data/hri/train_2k.json.gz').read_bytes()
    assert sha256(raw).hexdigest() == TRAIN_SHA
    package = json.loads(gzip.decompress(raw))
    originals = {int(e['episode_id']): e for e in package['episodes'] if e['scene_id'] == SCENE}
    furniture = json.loads((OUT/'furniture.json').read_text())
    original_furniture = {v['handle']: (k, v['room']) for k, v in furniture.items() if v['handle'] != 'floor'}
    categories = {r['id']: r['clean_category'] for r in csv.DictReader(
        (ROOT/'data/hri/data/hssd-partnr-ci/metadata/object_categories_filtered.csv').open())}
    authored = json.loads((OUT/'design.json').read_text())
    scenarios, episodes = [], []
    for number, (slug, title, context, opening, moves, before, order_text) in enumerate(authored, 1):
        eid = str(9000 + number)
        ep = deepcopy(originals[545])
        ep.update(episode_id=eid, rigid_objs=[], name_to_receptacle={}, info={'task_gen':'authored_household_long', 'object_labels':{},
                  'initial_state':[]}, evaluation_propositions=[])
        goals = []
        assignments = {'human': [], 'robot': []}
        world_positions = []
        for i, (source_id, index, label, destination, agent) in enumerate(moves):
            source = originals[source_id]
            template, pose = source['rigid_objs'][index]
            handle, support = list(source['name_to_receptacle'].items())[index]
            asset_id = template.split('.')[0]
            assert handle == asset_id + '_:0000' and handle not in ep['name_to_receptacle'], (slug, handle)
            assert label == categories[asset_id], (slug, label, categories[asset_id])
            source_name, source_room = original_furniture[support.split('|')[0]]
            en, ko, room_prefix, target = DESTINATIONS[destination]
            targets = {k:v['handle'] for k,v in furniture.items() if v['room'].startswith(room_prefix)
                       and (k == target or k.rpartition('_')[0] == target)}
            assert targets and support.split('|')[0] not in targets.values(), (slug, template, targets)
            xyz = [row[3] for row in pose[:3]]
            assert all(sum((x-y)**2 for x,y in zip(xyz,other))>.12**2 for other in world_positions)
            world_positions.append(xyz)
            ep['rigid_objs'].append([template, pose]); ep['name_to_receptacle'][handle] = support
            ep['info']['initial_state'].append({'number':1,'object_classes':[label],
                   'furniture_names':[source_name],'allowed_regions':[source_room]})
            handles = list(targets.values())
            ep['evaluation_propositions'].append({'function_name':'is_on_top','args':{
                'object_handles':[handle],'receptacle_handles':handles,'number':1,'is_same_receptacle':False}})
            english = label.replace('_', ' ') if label != 'spicemill' else 'spice mill'
            goals.append({'index':i, 'agent':agent, 'object_en':english, 'object_ko':OBJECT_KO[label],
                          'destination_en':en, 'destination_ko':ko, 'object_handle':handle,
                          'receptacle_handles':handles, 'destination_nodes':list(targets),
                          'source_episode_id':str(source_id),'source_rigid_index':index,
                          'initial_support':source_name,'initial_room':source_room})
            assignments[agent].append('the ' + english + ' on ' + en)
        human = [g['index'] for g in goals if g['agent']=='human']
        robot = [g['index'] for g in goals if g['agent']=='robot']
        assert len(human)==len(robot)==2
        assert all(0<=a<len(goals) and b in robot and a!=b for a,b in before)
        sentence = (opening + ' The human partner will put ' + ' and '.join(assignments['human']) +
                    '. Spot, please put ' + ' and '.join(assignments['robot']) + '.')
        ep['instruction'] = sentence + (' '+order_text if order_text else '')
        ep['evaluation_constraints'] = [
            {'type':'TemporalConstraint','args':{'dag_edges':[],'n_propositions':len(goals)}},
            {'type':'TerminalSatisfactionConstraint','args':{'proposition_indices':list(range(len(goals))),'n_propositions':None}}]
        episodes.append(ep)
        scenarios.append({'episode_id':eid,'title_ko':title,'context_ko':context,'slug':slug,
                          'instruction':ep['instruction'],'seed':2026112800+number,
                          'human_order':'forward' if number%2==1 else 'reverse',
                          'human_goal_indices':human,'robot_goal_indices':robot,'placement_order':before,
                          'order_instruction_en':order_text,'goals':goals})
    assert len(episodes)==10
    dataset = gzip.compress(json.dumps({'config':package['config'],'episodes':episodes},
                  ensure_ascii=False,separators=(',',':')).encode(),mtime=0)
    (OUT/'episodes.json.gz').write_bytes(dataset)
    manifest = {'scene_id':SCENE,'source_train_sha256':TRAIN_SHA,'dataset_sha256':sha256(dataset).hexdigest(),
                'goal_semantics':'Four terminal native is_on_top goals; named agent and public order are separate collaboration criteria.',
                'scenarios':scenarios}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f'{len(episodes)} authored house tasks, {sum(len(s["goals"]) for s in scenarios)} placement goals')


if __name__ == '__main__':
    main()
