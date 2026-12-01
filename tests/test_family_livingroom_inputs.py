import json
from pathlib import Path
from contextlib import contextmanager
import uuid
import unittest

from household_state_bench.family_livingroom_inputs import export_input, parse_action, load_protocol, LocalLivingroomQwen
from household_state_bench.family_qwen_policy import IMAGE_TOKEN, digest


@contextmanager
def fixture_directory():
    # Windows managed sandbox does not grant child access to mkdtemp(mode=0700).
    # Retain these tiny CPU fixtures in ignored build/, with normal inherited ACLs.
    path = Path(__file__).resolve().parents[1]/'build/livingroom_input_tests'/uuid.uuid4().hex
    path.mkdir(parents=True)
    yield path


class LivingroomInputs(unittest.TestCase):
    def test_public_timing_matches_canonical_builder_and_current_profile(self):
        import importlib.util
        from household_state_bench.family_livingroom_config import timing_config
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('livingroom_protocol_builder',root/'scripts/prepare_family_livingroom_protocol.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        protocol=load_protocol()
        self.assertEqual(protocol,module.build_protocol())
        self.assertEqual(protocol['timing_profile'],timing_config())
        self.assertEqual(protocol['pack_seconds'],5.)
        self.assertEqual(protocol['pack_visible_hold_seconds']+protocol['pack_lower_seconds'],5.)
        self.assertNotIn('30 native seconds',protocol['neutral_prompt'])
        self.assertFalse(protocol['private_human_future_exposed'])

    def test_new_bag_command_and_no_pack_robot_command(self):
        protocol = load_protocol()
        self.assertEqual(parse_action('SUPPLY_BAG backpack', protocol)['verb'], 'SUPPLY_BAG')
        for wrong in ('PACK reading_book', 'SUPPLY_BAG unknown', 'WAIT\nSUPPLY_BAG backpack'):
            with self.assertRaises(ValueError):
                parse_action(wrong, protocol)

    def test_staging_has_all_static_bag_commands_and_no_private_next_answer(self):
        protocol=load_protocol();stage=protocol['staging_contract']
        self.assertEqual((stage['bag_work_slots'],stage['bag_waiting_slots'],stage['shared_item_slots']),(1,1,2))
        self.assertTrue(stage['other_bag_prefetch_permitted'])
        self.assertEqual(stage['waiting_bag_promotion'],'EXPLICIT_SUPPLY_BAG_TRANSPORT')
        self.assertFalse(stage['static_action_mask']);self.assertEqual(len(protocol['complete_static_grammar']),33)
        for bag in ('backpack','suitcase','lunch_cooler','toiletry_bag'):
            self.assertEqual(parse_action('SUPPLY_BAG '+bag,protocol)['object_id'],bag)
        for private in ('private_priority_01','private_priority_02','private_priority_03','selected_private_policy'):
            self.assertNotIn(private,protocol['neutral_prompt'])

    def test_actual_images_and_public_request_boundary(self):
        from PIL import Image
        with fixture_directory() as temp:
            folder = Path(temp)/'sample'
            capture = dict(frames={name: Image.new('RGB', (80, 60), (20+i,30,40))
                                  for i,name in enumerate(('bird','human','robot'))}, projected_labels=[])
            current = dict(tick=0, native_time_seconds=0., private_next_bag='SECRET', packed_counts={'SECRET':12})
            protocol = load_protocol()
            meta = export_input(folder, capture, current, protocol)
            for text in ((folder/'prompt.txt').read_text(), json.dumps(meta)):
                self.assertNotIn('SECRET', text)
            client = LocalLivingroomQwen.__new__(LocalLivingroomQwen)
            client.served_model='qwen3.8-27b'
            captured=[]
            def request(route, payload):
                captured.append(payload)
                return dict(model=client.served_model, prompt_token_ids=[IMAGE_TOKEN, 1, IMAGE_TOKEN, 1, IMAGE_TOKEN],
                    choices=[dict(message=dict(content='SUPPLY_BAG backpack'), token_ids=[1,2])])
            client.request=request
            result=client.choose(folder, [], protocol)
            self.assertEqual(result['action']['verb'], 'SUPPLY_BAG')
            self.assertEqual(len(captured[0]['messages'][0]['content']), 4)
            self.assertNotIn('SECRET', json.dumps(captured))
            self.assertFalse(result['output_repaired'])
            self.assertFalse(result['training'])

    def test_tampered_image_rejected_before_model(self):
        from PIL import Image
        with fixture_directory() as temp:
            folder=Path(temp)/'sample'
            capture=dict(frames={name:Image.new('RGB',(10,10)) for name in ('bird','human','robot')},projected_labels=[])
            protocol=load_protocol()
            export_input(folder,capture,dict(tick=1,native_time_seconds=.1),protocol)
            (folder/'human.png').write_bytes(b'bad')
            client=LocalLivingroomQwen.__new__(LocalLivingroomQwen)
            client.served_model='qwen3.8-27b'
            client.request=lambda *args: self.fail('Model must not be requested for changed input bytes')
            with self.assertRaises(ValueError): client.choose(folder,[],protocol)

    def test_changed_prompt_and_self_updated_metadata_cannot_leak_future(self):
        from PIL import Image
        with fixture_directory() as temp:
            folder=Path(temp)/'sample'
            capture=dict(frames={name:Image.new('RGB',(10,10)) for name in ('bird','human','robot')},projected_labels=[])
            protocol=load_protocol()
            export_input(folder,capture,dict(tick=1,native_time_seconds=.1),protocol)
            path=folder/'prompt.txt'
            path.write_text(path.read_text()+'SECRET_FUTURE_ORDER',encoding='utf-8')
            meta=json.loads((folder/'metadata.json').read_text())
            meta['prompt']['sha256']=digest(path.read_bytes())
            (folder/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
            client=LocalLivingroomQwen.__new__(LocalLivingroomQwen)
            client.served_model='qwen3.8-27b'
            client.request=lambda *args: self.fail('A changed prompt must not reach inference')
            with self.assertRaises(ValueError): client.choose(folder,[],protocol)


if __name__ == '__main__': unittest.main()
