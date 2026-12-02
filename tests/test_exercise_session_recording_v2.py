"""New static-input and continuous-recording boundaries; no native/model IO."""
import hashlib
import json
from pathlib import Path
import shutil
import types
import unittest
import uuid
from unittest.mock import patch

import numpy as np
from PIL import Image

from household_state_bench.exercise_session_recording_v2 import (
    FIXTURE_IDS,LOGICAL_IDS,STATIC_ACTIONS,SessionRecorderV2,export_session_input,
)
from household_state_bench.family_visualization import audit_frame_sequence
from household_state_bench.public_scene_qwen import public_request


def capture_fixture():
    frames={name:Image.new('RGB',(440,330)if name=='bird'else(220,140),colour)
            for name,colour in [('bird',(41,62,82)),('human',(91,41,24)),('robot',(23,77,44))]}
    labels=[dict(key=key,label='SECRET_NOT_AN_ID',current_state='SECRET_LEASE',
                 x=50+(i%4)*90,y=45+(i//4)*85,on_screen=True)
            for i,key in enumerate(LOGICAL_IDS+FIXTURE_IDS+('human','robot'))]
    labels.append(dict(key='PRIVATE_NEXT_ACTION',label='SECRET_FUTURE',x=200,y=100,on_screen=True))
    return dict(frames=frames,cameras={k:dict(mode='external_tracking'if k!='bird'else'fixed_overhead')for k in frames},
                projected_labels=labels)


def public_protocol():
    prompt='Complete the four exercises and tidy released equipment.\n'+'\n'.join(STATIC_ACTIONS)
    return dict(neutral_prompt=prompt,neutral_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                complete_static_grammar=list(STATIC_ACTIONS),private_next='SECRET_FUTURE')


class FakeWriter:
    """Synthetic CPU sink, explicitly not an encoded or native video."""
    def __init__(self,path):self.path=Path(path);self.frames=[]
    def append_data(self,frame):self.frames.append(np.asarray(frame).copy())
    def close(self):self.path.write_bytes(b'SYNTHETIC_CPU_WRITER_NOT_A_VIDEO')


class SessionRecordingBoundaries(unittest.TestCase):
    def setUp(self):
        self.parent=Path(__file__).resolve().parents[1]/'build/exercise_session_recording_cpu'
        self.root=self.parent/uuid.uuid4().hex;self.root.mkdir(parents=True,exist_ok=False)

    def tearDown(self):
        target=self.root.resolve();parent=self.parent.resolve()
        if not target.is_relative_to(parent)or target==parent:raise RuntimeError('Unsafe test cleanup path')
        shutil.rmtree(target)

    def world(self):
        clock=types.SimpleNamespace(time=0.,get_world_time=lambda:clock.time)
        world=types.SimpleNamespace(out=self.root,logical_keys=LOGICAL_IDS,fixture_keys=FIXTURE_IDS,
            tick=0,sim=clock,np=np,font=None,events=[],execution_mode='reference',
            hands_empty=lambda:True,private_schedule='SECRET_FUTURE',capture_now=lambda target:capture_fixture())
        return world

    def test_export_uses_all_physical_ids_and_static_text_without_mutating_raw_pixels(self):
        capture=capture_fixture();before={k:v.tobytes()for k,v in capture['frames'].items()}
        current=dict(tick=9,native_time_seconds=.896,private_order='SECRET_FUTURE',
                     current_objects=[dict(id='kettlebell',use_lease='SECRET_LEASE',sets_left=4)],
                     captions=['SECRET_GT'])
        sample=self.root/'sample'
        metadata=export_session_input(sample,capture,current,public_protocol(),
            logical_keys=LOGICAL_IDS,fixture_keys=FIXTURE_IDS)
        self.assertEqual(set(x['id']for x in metadata['identity_labels']),set(LOGICAL_IDS+FIXTURE_IDS+('human','robot')))
        self.assertEqual(metadata['fixture_identity_ids'],list(FIXTURE_IDS))
        self.assertEqual(len(metadata['model_images']),3)
        for key in('bird','human','robot'):
            self.assertEqual(capture['frames'][key].tobytes(),before[key])
            with Image.open(sample/(key+'.png'))as saved:self.assertEqual(saved.tobytes(),before[key])
        with Image.open(sample/'model_bird.png')as labelled:self.assertNotEqual(labelled.tobytes(),before['bird'])
        payload,receipt=public_request(sample,[dict(action='WAIT',outcome='ACK',private_next='SECRET_GT')],public_protocol())
        self.assertNotIn('SECRET',json.dumps(payload))
        self.assertNotIn('SECRET',json.dumps(metadata))
        self.assertFalse(metadata['model_request_sent']);self.assertFalse(metadata['history_supplied'])
        self.assertEqual(receipt['own_feedback_count'],1)
        with self.assertRaises(ValueError):
            export_session_input(self.root/'bad',capture,current,public_protocol(),
                logical_keys=('barbell',),fixture_keys=FIXTURE_IDS)
        self.assertFalse((self.root/'bad').exists())

    def test_continuity_and_final_hold_keep_every_tick_separate_from_viewer(self):
        world=self.world();writers=[]
        def writer(path):writers.append(FakeWriter(path));return writers[-1]
        with patch('household_state_bench.exercise_session_recording_v2._open_writer',side_effect=writer):
            recorder=SessionRecorderV2(world,public_protocol())
            recorder.capture(robot_action='WAIT',human_action='Rest',current_objects=[],sample='initial')
            world.tick=2;world.sim.time=.2
            with self.assertRaises(ValueError):recorder.capture(robot_action='WAIT',human_action='Rest',current_objects=[])
            world.tick=1;world.sim.time=.1
            recorder.capture(robot_action='WAIT',human_action='ArmCurl',current_objects=[],work_target=[0,1,0])
            recorder.capture(robot_action='WAIT',human_action='ArmCurl',current_objects=[],final_hold=True)
            world.tick=2;world.sim.time=.2
            with self.assertRaises(ValueError):recorder.capture(robot_action='WAIT',human_action='Rest',current_objects=[])
            manifest=recorder.close();recorder.close()
        rows=[json.loads(x)for x in(self.root/'frame_metadata.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([x['control_tick']for x in rows],[0,1,1])
        self.assertEqual([x['final_hold']for x in rows],[False,False,True])
        self.assertEqual(len(writers[0].frames),3);self.assertEqual(manifest['frames'],3)
        self.assertEqual(len(list((self.root/'raw_frames').glob('*.png'))),9)
        self.assertTrue(all(x['three_views_same_paused_native_clock_checked']for x in rows))
        self.assertTrue(all(not x['viewer_frame_is_model_input']for x in rows))
        audit=audit_frame_sequence([dict(tick=x['control_tick'],native_time_seconds=x['native_time_seconds'],final_hold=x['final_hold'])for x in rows])
        self.assertEqual(audit['actual_frames'],2);self.assertEqual(audit['final_hold_frames'],1)
        self.assertEqual(manifest['post_encoding_decode_and_independent_source_alignment'],'PENDING')
        self.assertIn('external',rows[0]['camera_semantics'])

    def test_time_advance_during_capture_fails_before_a_frame_is_committed(self):
        world=self.world();writer=FakeWriter(self.root/'exercise_session_reference.mp4')
        def unsafe(target):world.sim.time=.1;return capture_fixture()
        world.capture_now=unsafe
        with patch('household_state_bench.exercise_session_recording_v2._open_writer',return_value=writer):
            recorder=SessionRecorderV2(world,public_protocol())
            with self.assertRaises(RuntimeError):
                recorder.capture(robot_action='WAIT',human_action='Rest',current_objects=[])
            manifest=recorder.close()
        self.assertEqual(manifest['status'],'NO_FRAMES_CAPTURED')
        self.assertEqual(writer.frames,[])
        self.assertEqual((self.root/'frame_metadata.jsonl').read_text(encoding='utf-8'),'')
        self.assertEqual(list((self.root/'raw_frames').iterdir()),[])


if __name__=='__main__':unittest.main()
