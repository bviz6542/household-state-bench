import unittest
from pathlib import Path
import uuid
from household_state_bench.hygiene_v2_protocol import GRAMMAR,parse_action,prompt,export_inputs


class PublicEveningCareProtocolTests(unittest.TestCase):
    def test_complete_static_catalog_and_literal_parser(self):
        self.assertEqual(len(GRAMMAR),19);self.assertEqual(len(set(GRAMMAR)),19)
        for action in GRAMMAR:self.assertEqual(parse_action(action),action)
        for text in ('```WAIT```','WAIT\nSUPPLY_ITEM face_towel','SUPPLY_ITEM shower_gel','Here is my action: WAIT'):
            with self.assertRaises(ValueError):parse_action(text)

    def test_prompt_is_static_without_private_scheduler_inputs(self):
        a=prompt();self.assertEqual(a,prompt())
        self.assertIn('Basin tools',a);self.assertIn('may self-fetch',a)
        self.assertNotIn('private_policy_id',a);self.assertNotIn('ground_truth',a)
        self.assertNotIn('next_recommended',a);self.assertNotIn('shower',a.lower())

    def test_export_keeps_three_input_views_separate_from_viewer_progress(self):
        from PIL import Image
        images={v:Image.new('RGB',(32,24),(20+i*20,50,80)) for i,v in enumerate(('bird','human','robot'))}
        out=Path(__file__).resolve().parents[1]/'build/hygiene-v2'/('protocol_test_'+uuid.uuid4().hex)
        captured=dict(frames=images,projected_labels=[dict(key='VIEWER_GT',label='secret_next_work')],cameras={})
        row=export_inputs(out,captured,dict(tick=7,native_time_seconds=.7,captions=[]),condition='raw_vision')
        self.assertEqual(row['model_images'],['bird.png','human.png','robot.png'])
        self.assertFalse(row['viewer_overlay_is_model_input']);self.assertFalse(row['contains_private_future'])
        self.assertNotIn('secret_next_work',(out/'prompt.txt').read_text())
        self.assertEqual(Image.open(out/'bird.png').getpixel((0,0)),(20,50,80))

    def test_export_rejects_private_membership_before_writing_files(self):
        from PIL import Image
        images={v:Image.new('RGB',(8,8)) for v in ('bird','human','robot')}
        out=Path(__file__).resolve().parents[1]/'build/hygiene-v2'/('protocol_reject_'+uuid.uuid4().hex)
        with self.assertRaisesRegex(ValueError,'Private'):
            export_inputs(out,images,dict(tick=0,native_time_seconds=0,current_objects=[dict(id='face_towel',inside='future_goal')]))
        self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
