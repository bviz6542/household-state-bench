import copy
import hashlib
import json
from pathlib import Path
import sys
import shutil
import unittest
import uuid

from household_state_bench.exercise_execution import freeze_plan,verify_plan
from household_state_bench.exercise_native_world import validate_layout
from household_state_bench.exercise_recording import export_input

REPO=Path(__file__).resolve().parents[1]


def fixture_layout():
    """Synthetic geometry numbers exercise only validation, not actual fit."""
    p=lambda:{'position':[0.,0.,0.],'rotation_xyzw':[0.,0.,0.,1.]}
    return {'schema_version':1,'scene_id':'102817140','scene_transform_rows':[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
      'floor_y':0.,'actor_starts':{k:{'position':[0.,0.,0.],'yaw':0.}for k in ('human','robot')},
      'human_lift':{'position':[0.,0.,0.],'yaw':0.},'human_next':{'position':[0.,0.,0.],'yaw':0.},
      'robot_approaches':{z:[0.,0.,0.]for z in ('lift_zone','next_station','equipment_storage','linen_home','used_towel_home')},
      'support_ids':{z:[-1]for z in ('lift_zone','next_station','equipment_storage','linen_home','used_towel_home')},
      'object_initials':{k:p()for k in ('barbell','yoga_block','hand_towel','yoga_mat')},
      'destinations':{'next_station':{k:p()for k in ('yoga_block','hand_towel')},
                      'equipment_storage':{k:p()for k in ('barbell','yoga_block')},
                      'linen_home':{'hand_towel':p()},'used_towel_home':{'hand_towel':p()}},
      'lift_region_xz':{'min':[-1.,-1.],'max':[1.,1.]},'overhead':{'eye':[0.,3.,0.],'target':[0.,0.,0.]},
      'grip_anchors_mesh':{k:[0.,0.,0.]for k in ('barbell','yoga_block','hand_towel')}}


class ExerciseExecutionTests(unittest.TestCase):
    def setUp(self):
        (REPO/'build').mkdir(exist_ok=True)
        self.directory=REPO/'build'/('exercise_test_'+uuid.uuid4().hex)
        self.directory.mkdir()
    def tearDown(self):
        if not self.directory.resolve().is_relative_to((REPO/'build').resolve()):
            raise RuntimeError('Refuse fixture cleanup outside the exact workspace build directory')
        shutil.rmtree(self.directory)

    def inputs(self):
        values={}
        for key in ('humanoid_urdf','humanoid_motion','dataset'):
            path=self.directory/(key+'.synthetic');path.write_bytes(b'CPU test fixture only; no native content')
            values[key]=str(path)
        runtime=self.directory/'runtime.json';runtime.write_text(json.dumps(values))
        layout=self.directory/'layout.json';layout.write_text(json.dumps(fixture_layout()))
        return runtime,layout

    def test_layout_requires_explicit_poses_and_cannot_scale_bar(self):
        layout=fixture_layout();self.assertEqual(validate_layout(layout),layout)
        del layout['object_initials']['barbell']
        with self.assertRaises(ValueError):validate_layout(layout)
        layout=fixture_layout();layout['scene_transform_rows'][2][2]=.8
        with self.assertRaises(ValueError):validate_layout(layout)

    def test_cpu_freeze_is_pinned_and_does_not_initialize_native(self):
        runtime,layout=self.inputs()
        plan=freeze_plan(REPO,runtime,layout,self.directory/'not-created-output',123,'prerequisites')
        self.assertTrue(verify_plan(plan,REPO));self.assertFalse(Path(plan['output']).exists())
        self.assertNotIn('habitat_sim',sys.modules)
        self.assertTrue(any(x['path'].endswith('test_exercise_workflow.py')for x in plan['source_files']))
        layout.write_text('{}')
        with self.assertRaises(ValueError):verify_plan(plan,REPO)

    def test_run_output_and_source_escape_are_rejected(self):
        runtime,layout=self.inputs()
        plan=freeze_plan(REPO,runtime,layout,self.directory/'out',123,'prerequisites')
        bad=copy.deepcopy(plan);bad['source_files'][0]['path']='../outside.py'
        with self.assertRaises(ValueError):verify_plan(bad,REPO)
        Path(plan['output']).mkdir()
        with self.assertRaises(FileExistsError):verify_plan(plan,REPO)

    def test_reference_cannot_freeze_without_real_prerequisite_links(self):
        runtime,layout=self.inputs()
        with self.assertRaises(ValueError):freeze_plan(REPO,runtime,layout,self.directory/'out',124,'reference')

    def test_unknown_mode_and_changed_native_input_are_rejected(self):
        runtime,layout=self.inputs()
        plan=freeze_plan(REPO,runtime,layout,self.directory/'out',125,'prerequisites')
        bad=copy.deepcopy(plan);bad['mode']='unreviewed_bypass'
        with self.assertRaises(ValueError):verify_plan(bad,REPO)
        Path(plan['external_native_inputs'][0]['path']).write_bytes(b'changed native rig')
        with self.assertRaises(ValueError):verify_plan(plan,REPO)

    def test_unchanged_runtime_link_cannot_resolve_to_a_new_target(self):
        from unittest.mock import patch
        runtime,layout=self.inputs()
        plan=freeze_plan(REPO,runtime,layout,self.directory/'out',126,'prerequisites')
        values=json.loads(runtime.read_text())
        original=Path(values['humanoid_urdf']);new=self.directory/'other_target.synthetic'
        new.write_bytes(original.read_bytes())
        resolve=Path.resolve
        def retarget(path,*args,**kwargs):
            return resolve(new,*args,**kwargs) if path==original else resolve(path,*args,**kwargs)
        with patch.object(Path,'resolve',retarget):
            with self.assertRaisesRegex(ValueError,'runtime role'):
                verify_plan(plan,REPO)

    def test_authoring_and_packaged_scenario_match(self):
        author=REPO/'benchmark/scenarios/home_exercise_v1'
        packaged=REPO/'src/household_state_bench/data/scenarios/home_exercise_v1'
        for source in author.rglob('*.json'):
            self.assertEqual(source.read_bytes(),(packaged/source.relative_to(author)).read_bytes())

    def test_three_image_export_uses_exercise_prompt_not_family_goal(self):
        from PIL import Image
        views={'frames':{name:Image.new('RGB',(16,16))for name in ('bird','human','robot')},
               'cameras':{'all':'synthetic test only'},'projected_labels':[]}
        protocol=json.loads((REPO/'benchmark/scenarios/home_exercise_v1/inference_protocol.json').read_text(encoding='utf8'))
        current={'tick':0,'native_time_seconds':0.,'robot_action':'WAIT','human_action':'WALK',
                 'current_objects':[],'captions':[]}
        record=export_input(self.directory/'sample',views,current,protocol,condition='raw_vision')
        prompt=(self.directory/'sample/prompt.txt').read_text(encoding='utf8')
        self.assertIn('barbell',prompt);self.assertNotIn('SelectBag',prompt)
        self.assertEqual([x['path']for x in record['selected_images']],['bird.png','human.png','robot.png'])
        self.assertFalse(record['model_request_sent'])
        current['private_policy']='towel_first'
        with self.assertRaises(ValueError):export_input(self.directory/'leak',views,current,protocol,condition='raw_vision')


if __name__=='__main__':unittest.main()
