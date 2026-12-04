"""Real saved-array producer/consumer CPU integration, not native evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

import numpy as np
from household_state_bench.hygiene_v2_garment_evidence import GarmentEvidenceBlocked
from household_state_bench.hygiene_v3_wearing_state import capture_current_observability


class CurrentObservabilityProducerTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(__file__).resolve().parents[1]/'build/h3-current-view'/uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.state=dict(tick=10,native_time_seconds=1.,human_native_id=317,
                        human_world=np.eye(4).tolist(),human_joints=[0.,0.,0.,1.])
        self.view=dict(measurement_source='native_render_object_id',id_encoding='native_object_id',
            sensor_uuid='CPU_SYNTHETIC_QA',state=deepcopy(self.state),capture_time_before=1.,capture_time_after=1.,
            camera=dict(world=np.eye(4).tolist(),projection=np.eye(4).tolist()))
        rgb=np.zeros((4,4,3),dtype=np.uint8);ids=np.full((4,4),-1,dtype=np.int32)
        ids[:2,:2]=400;ids[3,0]=401
        for key,array in [('rgb',rgb),('object_ids',ids)]:
            path=self.root/(key+'.npy');np.save(path,array,allow_pickle=False);self.view[key+'_npy']=str(path)
        self.calls=[]

    def provider(self,role):
        self.calls.append(role)
        return dict(views=[self.view],metadata_path=str(self.root/'metadata.json'),
                    bindings=dict(state=deepcopy(self.state)))

    def test_current_consumer_loads_actual_producer_format_and_keeps_visibility_separate(self):
        result=capture_current_observability(SimpleNamespace(capture=self.provider),dict(torso=400,arm=401,leg=402))
        self.assertEqual(result['per_part_view_native_ID_pixels'],dict(torso=[4],arm=[1],leg=[0]))
        self.assertEqual(result['per_part_status']['torso'],'VISIBLE_CONFIRMED')
        self.assertEqual(result['per_part_status']['arm'],'NOT_VISIBLE_CAUSE_UNRESOLVED')
        self.assertEqual(result['per_part_status']['leg'],'NOT_VISIBLE_CAUSE_UNRESOLVED')
        self.assertFalse(result['modeled_wearing_predicate'])
        self.assertTrue(result['private_QA_only_not_model_input'])
        self.assertEqual(self.calls,['H3_CURRENT_OBSERVABILITY_NOT_WEARING_GATE'])

    def test_real_producer_rejects_mixed_time_rather_than_fabricating_visibility(self):
        self.view['capture_time_after']=1.1
        with self.assertRaises(GarmentEvidenceBlocked):
            capture_current_observability(SimpleNamespace(capture=self.provider),dict(torso=400))


if __name__=='__main__':unittest.main()
