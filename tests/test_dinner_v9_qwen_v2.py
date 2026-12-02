"""New numeric-binding boundaries only; no simulator/model/server execution."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import uuid

import numpy as np

from household_state_bench.dinner_model_input import _point
from household_state_bench.dinner_v9_qwen import REGIONS, CATALOG, build_request, export_sample
from household_state_bench.dinner_v9_qwen_v2 import DinnerV9ModelLoop, normalize_public_regions


def fresh_directory():
    root=Path(__file__).resolve().parents[1]/'build/unit-fixtures/dinner-v9-qwen-v2'
    root.mkdir(parents=True,exist_ok=True)
    path=root/uuid.uuid4().hex;path.mkdir();return path


class DinnerV9NumericBinding(unittest.TestCase):
    def test_actual_numpy_station_list_is_normalized_without_changing_coordinates(self):
        # Native builds each public station by list(np.asarray(...,dtype=float)).
        # This retains numpy.float64, rejected by the shared strict validator.
        for dtype in(np.float64,np.float32):
            original=np.asarray([1.25,-2.5,3.75],dtype=dtype)
            source={k:list(original)for k in REGIONS};before=deepcopy(source)
            with self.assertRaisesRegex(ValueError,'Three finite native coordinates required'):_point(source[REGIONS[0]])
            normalized=normalize_public_regions(source)
            self.assertEqual(normalized,{k:[1.25,-2.5,3.75]for k in REGIONS})
            self.assertTrue(all(type(v)is float for point in normalized.values()for v in point))
            self.assertEqual(_point(normalized[REGIONS[0]]),[1.25,-2.5,3.75])
            self.assertEqual(source,before)
            self.assertTrue(all(type(v)is dtype for point in source.values()for v in point))

    def test_nonfinite_private_extra_or_nonnumeric_coordinates_cannot_cross_boundary(self):
        source={k:[1.,2.,3.]for k in REGIONS}
        for value in([float('nan'),0.,0.],[float('inf'),0.,0.],[True,0.,0.],['1',0.,0.],[0.,0.],'123'):
            with self.subTest(value=value):
                bad=dict(source);bad[REGIONS[0]]=value
                with self.assertRaises(ValueError):normalize_public_regions(bad)
        for bad in(dict(source,private_next_target=[0.,0.,0.]),{k:v for k,v in source.items()if k!=REGIONS[0]}):
            with self.assertRaises(ValueError):normalize_public_regions(bad)

    def test_normalized_loop_exports_unchanged_three_view_public_request(self):
        from PIL import Image
        out=fresh_directory();fake_model=object()
        source={k:list(np.asarray([0.,0.,0.],dtype=float))for k in REGIONS}
        loop=DinnerV9ModelLoop(out,port=1,model_root='unused',region_anchors=source,native_clock=lambda:0.,model=fake_model)
        self.assertIs(loop.model,fake_model);self.assertEqual(loop.protocol['static_action_catalog'],list(CATALOG))
        I=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        frames={k:Image.new('RGB',(1200,900)if k=='bird'else(776,400),(40,60,80))for k in('bird','human','robot')}
        cameras={k:dict(view=I,projection=I,width=v.width,height=v.height)for k,v in frames.items()}
        packet=dict(tick=0,native_time_seconds=0.,frame_id=0,frames=frames,cameras=cameras,identity_positions=[],
            fixed_kitchen_observation=dict(tick=0,native_time_seconds=0.,image=Image.new('RGB',(600,600)),
                camera=dict(view=I,projection=I,width=600,height=600)))
        sample=loop.samples/'decision_0000';export_sample(sample,packet,[],loop.regions,0)
        request=build_request(sample,[])
        self.assertEqual([v['type']for v in request['messages'][0]['content']],['image_url']*3+['text'])
        self.assertEqual(request['max_tokens'],192);self.assertEqual(request['chat_template_kwargs'],{'enable_thinking':False})
        self.assertEqual(request['messages'][0]['content'][-1]['text'].split('COMPLETE STATIC ACTION CATALOG\n')[1].splitlines(),list(CATALOG))
        proof=json.loads((out/'public_coordinate_binding_v2.json').read_text())
        self.assertFalse(proof['simulator_geometry_modified']);self.assertFalse(proof['model_request_sent_by_binding'])
        self.assertFalse(list(out.rglob('inference_request.json')))

    def test_inner_error_trace_keeps_original_error_and_owned_close(self):
        from household_state_bench import native_dinner_reference as native
        out=fresh_directory();closed=[]
        args=NS(coordinate_binding_version=2,out=str(out),_owned_environment=NS(env=NS(close=lambda:closed.append(True))))
        with patch.object(native,'_execute',side_effect=ValueError('original numeric boundary error')):
            with self.assertRaisesRegex(ValueError,'original numeric boundary error'):native.run(args)
        self.assertEqual(closed,[True]);self.assertTrue(json.loads((out/'owned_cleanup.json').read_text())['owned_environment_closed'])
        trace=(out/'runtime_inner_traceback_v2.txt').read_text()
        self.assertIn('ValueError: original numeric boundary error',trace)
        # Exclusive diagnostics never overwrite the first error evidence.
        with patch.object(native,'_execute',side_effect=RuntimeError('second error')):
            with self.assertRaisesRegex(RuntimeError,'second error'):native.run(args)
        self.assertEqual((out/'runtime_inner_traceback_v2.txt').read_text(),trace)

    def test_v2_entry_rejects_a_v1_or_unpinned_plan_before_reusing_execute(self):
        scripts=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(scripts))
        try:import run_dinner_v9_qwen_worker_v2 as worker
        finally:sys.path.pop(0)
        repo=Path(__file__).resolve().parents[1]
        paths=worker.source_paths(repo)
        for rel in('scripts/run_dinner_v9_qwen_worker_v1.py','scripts/run_dinner_v9_qwen_worker_v2.py',
                    'src/household_state_bench/dinner_v9_qwen.py','src/household_state_bench/dinner_v9_qwen_v2.py'):
            self.assertIn(repo/rel,paths)
        args=NS(plan='unused',plan_sha='fixed')
        for plan in(dict(runtime_binding_version=1,native_controls={},source_sha256={}),
                    dict(runtime_binding_version=2,native_controls=dict(coordinate_binding_version=2),source_sha256={})):
            with patch.object(worker.v1,'digest',return_value='fixed'),patch.object(worker.v1,'read',return_value=plan),patch.object(worker.v1,'execute')as execute:
                with self.assertRaisesRegex(ValueError,'Explicit source-pinned V2 binding'):worker.execute(args)
                execute.assert_not_called()


if __name__=='__main__':unittest.main()
