"""New optional public-goal boundaries only; no SDK, scene or model."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unittest
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from household_state_bench.hygiene_v2_protocol import prompt,export_inputs,GRAMMAR
from household_state_bench.hygiene_v2_native_driver import validate_driver_plan
import test_hygiene_v2_native_driver as driver_fixtures
import test_hygiene_v3_workers as worker_fixtures
import run_hygiene_v3_reference as reference

PROFILE='bed_edge_seated_v1'


class BedEdgePublicProfileBoundaries(unittest.TestCase):
    def setUp(self):
        self.base=(ROOT/'build/h3-bed-edge-public-cpu').resolve()
        self.base.mkdir(parents=True,exist_ok=True)
        self.out=self.base/uuid.uuid4().hex

    def tearDown(self):
        if self.out.exists():
            if self.base not in self.out.resolve().parents:
                raise AssertionError('Refuse cleanup outside owned CPU fixture')
            shutil.rmtree(self.out)

    def test_legacy_prompt_exact_bytes_and_explicit_new_goal(self):
        # Actual 381e prompt output, evaluated once before this opt-in delta.
        self.assertEqual(hashlib.sha256(prompt().encode()).hexdigest(),
            '8c7f29ba97443c05acebcd6865729e6e13daa7f4c2ddc8161745bff2b20b3e53')
        self.assertEqual(prompt(),prompt(bed_rest_profile=None))
        text=prompt(bed_rest_profile=PROFILE)
        self.assertIn('sitting at the bed edge, not lying down',text)
        self.assertNotIn('ground_truth',text)
        self.assertEqual(len(GRAMMAR),19)
        with self.assertRaises(ValueError):prompt(bed_rest_profile='arrived_standing')

    def test_export_public_profile_same_three_images_and_no_private_future(self):
        from PIL import Image
        captured=dict(frames={v:Image.new('RGB',(16,12),(20,40,60))
            for v in ('bird','human','robot')},cameras={})
        row=export_inputs(self.out,captured,dict(tick=7,native_time_seconds=.7,captions=[]),
            condition='raw_vision',bed_rest_profile=PROFILE)
        self.assertEqual(row['bed_rest_profile'],PROFILE)
        self.assertEqual(row['model_images'],['bird.png','human.png','robot.png'])
        self.assertFalse(row['contains_private_future'])
        self.assertFalse(row['viewer_overlay_is_model_input'])
        self.assertEqual((self.out/'prompt.txt').read_text(encoding='utf-8'),prompt(bed_rest_profile=PROFILE))
        self.assertEqual(json.loads((self.out/'metadata.json').read_text())['bed_rest_profile'],PROFILE)

    def test_native_export_and_model_neutral_prompt_forward_same_profile(self):
        scene=ast.parse((ROOT/'src/household_state_bench/hygiene_v2_native_scene.py').read_text())
        call=next(n for n in ast.walk(scene) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id=='export_inputs')
        scope=dict(self=SimpleNamespace(plan={'observation_condition':'raw_vision','bed_rest_profile':PROFILE}),
            folder=self.out,views={},current={},export_inputs=lambda *a,**kw:kw)
        forwarded=eval(compile(ast.Expression(call),'<actual native export call>','eval'),scope)
        self.assertEqual(forwarded['bed_rest_profile'],PROFILE)
        model=ast.parse((ROOT/'src/household_state_bench/hygiene_v2_qwen_driver.py').read_text())
        choose=next(n for n in ast.walk(model) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Attribute) and n.func.attr=='choose')
        scope=dict(self=SimpleNamespace(w=SimpleNamespace(plan={'bed_rest_profile':PROFILE}),
            own_feedback=[],client=SimpleNamespace(choose=lambda sample,feedback,metadata:metadata)),
            sample=None,prompt=prompt,GRAMMAR=GRAMMAR)
        metadata=eval(compile(ast.Expression(choose),'<actual Qwen neutral prompt call>','eval'),scope)
        self.assertEqual(metadata['neutral_prompt'],prompt(bed_rest_profile=forwarded['bed_rest_profile']))
        self.assertEqual(metadata['complete_static_grammar'],list(GRAMMAR))

    def test_qualification_rejects_result_and_plan_profile_mismatch(self):
        fixture=worker_fixtures.WorkerBoundaries('runTest');fixture.setUp()
        try:
            p,task,result=fixture.qualification()
            reference.validate_reference_qualification(p)  # Legacy opt-out still matches.
            p['bed_rest_profile']=PROFILE
            with self.assertRaisesRegex(ValueError,'bed_rest_profile'):
                reference.validate_reference_qualification(p)
            result['bed_rest_profile']=PROFILE;fixture.freeze_qualification(p,task,result)
            with self.assertRaisesRegex(ValueError,'bed_rest_profile'):
                reference.validate_reference_qualification(p)
            task['bed_rest_profile']=PROFILE;fixture.freeze_qualification(p,task,result)
            review=reference.read(p['reference_visual_review']['path'])
            review['reference_result_sha256']=p['reference_qualification']['sha256']
            p['reference_visual_review']=worker_fixtures.write_json(fixture.repo/'visual_review.json',review)
            reference.validate_reference_qualification(p)
        finally:fixture.tearDown()

    def test_driver_accepts_explicit_seated_or_legacy_and_rejects_unknown(self):
        for value in (None,PROFILE):
            p=driver_fixtures.plan()
            if value is not None:p['bed_rest_profile']=value
            self.assertEqual(validate_driver_plan(p),p['phase_sample_counts'])
        with self.assertRaisesRegex(ValueError,'Unknown explicitly versioned'):
            validate_driver_plan({'bed_rest_profile':'arrived_standing'})

    def test_both_worker_results_publish_only_explicit_profile_metadata(self):
        for filename in ('run_hygiene_v3_reference.py','run_hygiene_v3_qwen.py'):
            tree=ast.parse((ROOT/'scripts'/filename).read_text())
            node=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
                and isinstance(n.test,ast.Compare)
                and any(isinstance(op,ast.IsNot) for op in n.test.ops)
                and any(isinstance(c,ast.Constant) and c.value=='bed_rest_profile' for c in ast.walk(n.test)))
            code=compile(ast.Module(body=[node],type_ignores=[]),filename,'exec')
            for p in ({},{'bed_rest_profile':PROFILE}):
                env=dict(p=p,result={});exec(code,env)
                self.assertEqual(env['result'],{} if not p else
                    dict(bed_rest_profile=PROFILE,ultimate_rest_goal='BED_EDGE_SEATED_REST'))


if __name__=='__main__':unittest.main()
