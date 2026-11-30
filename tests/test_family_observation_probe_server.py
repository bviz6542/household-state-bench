"""Real CPU request decoder checks; no model loading or serving."""
import ast
import base64
from copy import deepcopy
import importlib.util
import io
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


BASE = module('probe_original_server', 'serve_family_qwen.py')
PROBE = module('probe_new_server', 'serve_family_observation_probe.py')


class ProbeServerTests(unittest.TestCase):
    def packet(self):
        from PIL import Image
        stream = io.BytesIO()
        Image.new('RGB', (64, 64), (10, 20, 30)).save(stream, format='PNG')
        uri = 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')
        return dict(model='probe', messages=[dict(role='user', content=[
            dict(type='image_url', image_url=dict(url=uri)) for _ in range(3)
        ] + [dict(type='text', text='Four current-state questions.')])],
            temperature=0, top_p=1, repetition_penalty=1, max_tokens=512,
            return_token_ids=True, chat_template_kwargs=dict(enable_thinking=False))

    def test_explicit_probe_512_accepted_while_original_ceiling_remains(self):
        packet = self.packet()
        with self.assertRaises(ValueError):
            BASE.decode_messages(packet, 'probe')
        converted, images = PROBE.decode_messages(packet, 'probe')
        self.assertEqual(len(images), 3)
        self.assertEqual(len(converted[0]['content']), 4)
        self.assertEqual(packet['max_tokens'], 512)
        packet['max_tokens'] = 513
        with self.assertRaises(ValueError):
            PROBE.decode_messages(packet, 'probe')

    def test_same_strict_three_image_and_non_thinking_contract(self):
        packet = self.packet()
        wrong = deepcopy(packet)
        wrong['chat_template_kwargs']['enable_thinking'] = True
        with self.assertRaises(ValueError):
            PROBE.decode_messages(wrong, 'probe')
        wrong = deepcopy(packet)
        wrong['messages'][0]['content'].insert(0, wrong['messages'][0]['content'][0])
        with self.assertRaises(ValueError):
            PROBE.decode_messages(wrong, 'probe')

    def test_probe_script_remains_python39_parseable_and_explicitly_scoped(self):
        text = (ROOT / 'scripts/serve_family_observation_probe.py').read_text(encoding='utf-8')
        ast.parse(text, feature_version=(3, 9))
        self.assertIn("scope='selected_frame_observation_probe_only'", text)
        self.assertIn('max_generated_tokens_ceiling=512', text)


if __name__ == '__main__':
    unittest.main()
