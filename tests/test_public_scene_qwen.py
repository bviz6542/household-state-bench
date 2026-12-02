import hashlib
import json
from pathlib import Path
import unittest
import uuid
from unittest.mock import patch

from household_state_bench.public_scene_qwen import public_request, PublicSceneQwenClient


class PublicSceneQwenBoundaries(unittest.TestCase):
    def setUp(self):
        # Keep evidence inside the checkout; desktop sandbox temp ACLs differ
        # from ordinary user-created directories on Windows.
        self.root = Path(__file__).resolve().parents[1]/'build/public_scene_qwen_cpu_cases'/uuid.uuid4().hex
        self.root.mkdir(parents=True, exist_ok=False)

    def sample(self, root):
        from PIL import Image
        rows = []
        for name in ('bird', 'human', 'robot'):
            p = root/(name+'.png')
            Image.new('RGB', (64, 64)).save(p)
            rows.append(dict(view=name, path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        (root/'metadata.json').write_text(json.dumps({'model_images': rows}), encoding='utf-8')
        return dict(neutral_prompt='Help with the current task.', complete_static_grammar=['WAIT'])

    def test_private_extra_fields_never_enter_request(self):
        root = self.root; protocol = self.sample(root)
        feedback = [dict(action='WAIT', outcome='ACK', success=True,
                         private_next_action='SECRET_FUTURE', evaluator_answer='SECRET_GT')]
        payload, _ = public_request(root, feedback, protocol)
        wire = json.dumps(payload)
        self.assertNotIn('SECRET_', wire)
        self.assertEqual(len(payload['messages'][0]['content']), 4)

    def test_changed_image_fails_before_model_request(self):
        root = self.root; protocol = self.sample(root)
        (root/'bird.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            public_request(root, [], protocol)

    def test_invalid_model_text_preserved_without_fallback(self):
        root = self.root; protocol = self.sample(root)
        client = PublicSceneQwenClient('http://127.0.0.1:8000', root/'calls')
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return json.dumps({'choices': [{'message': {'content': 'WAIT then MOVE'}}]}).encode()
        with patch('household_state_bench.public_scene_qwen.urlopen', return_value=Response()):
            result = client.choose(root, [], protocol)
        self.assertEqual(result['raw_text'], 'WAIT then MOVE')
        self.assertIsNone(result['action'])
        self.assertFalse(result['valid'])
        self.assertFalse(result['output_repaired'])


if __name__ == '__main__':
    unittest.main()
