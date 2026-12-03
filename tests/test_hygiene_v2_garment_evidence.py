"""New CPU raw-pixel contracts only; fixtures are not native render evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

import numpy as np
from household_state_bench.hygiene_v2_garment_evidence import (
    PARTS, GarmentEvidenceBlocked, measure_activation, measure_current, make_visibility_probe)
from household_state_bench.hygiene_v2_motions import NativeGarmentRepresentation, UnsupportedMotion


class GarmentEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]/'build/hygiene-v2'/('garment_pixel_CPU_fixtures_'+uuid.uuid4().hex)
        cls.root.mkdir(parents=True)

    def setUp(self):
        self.folder=self.root/uuid.uuid4().hex;self.folder.mkdir()
        self.state=dict(tick=1,native_time_seconds=.1,human_native_id=1000,
                        human_world=np.eye(4).tolist(),human_joints=[0.,0.,0.,1.])
        parts={k:dict(native_id=2000+i,bone='measured_'+k,bone_native_id=1001+i,mesh_sha256='a'*64,
                      bone_world=np.eye(4).tolist(),bone_from_visual=np.eye(4).tolist(),actual_world=np.eye(4).tolist())
               for i,k in enumerate(PARTS)}
        self.bindings=dict(state=deepcopy(self.state),parts=parts)
        self.rgb=np.zeros((8,16,3),dtype=np.uint8);self.ids=np.full((8,16),-1,dtype=np.int32)
        for i,k in enumerate(PARTS):
            self.ids[2:4,2*i:2*i+2]=parts[k]['native_id'];self.rgb[2:4,2*i:2*i+2]=[20+20*i,100,200]
        self.before=self.capture('before',np.zeros_like(self.rgb),np.full_like(self.ids,-1),dict(self.state,tick=0,native_time_seconds=0.))
        self.after=self.capture('after',self.rgb,self.ids,self.state)

    def capture(self,name,rgb,ids,state):
        paths={}
        for key,a in (('rgb',rgb),('object_ids',ids)):
            p=self.folder/(name+'_'+key+'.npy');np.save(p,a,allow_pickle=False);paths[key+'_npy']=str(p)
        return dict(measurement_source='native_render_object_id',id_encoding='native_object_id',sensor_uuid='CPU_fake_QA',
                    state=deepcopy(state),capture_time_before=state['native_time_seconds'],capture_time_after=state['native_time_seconds'],
                    camera=dict(world=np.eye(4).tolist(),projection=np.eye(4).tolist()),**paths)

    def activation(self):return measure_activation([dict(before=self.before,after=self.after)],self.bindings)

    def test_measures_all_seven_parts_and_native_callback_shape(self):
        e=self.activation();self.assertEqual(len(e.rows),7)
        probe=make_visibility_probe(lambda:e,lambda:self.state,lambda:self.bindings)
        for i in range(7):
            row=probe(SimpleNamespace(object_id=2000+i))
            self.assertIs(row['visible'],True);self.assertEqual(row['hit_native_id'],2000+i)
            self.assertEqual(row['views'][0]['visible_pixel_count'],4)

    def test_representation_accepts_measured_part_metadata_without_mutating_probe(self):
        evidence=self.activation()
        probe=make_visibility_probe(lambda:evidence,lambda:self.state,lambda:self.bindings)
        garment=NativeGarmentRepresentation.__new__(NativeGarmentRepresentation)
        garment.bindings={part:dict(native_object=SimpleNamespace(object_id=row['native_id']))
                          for part,row in self.bindings['parts'].items()}
        returned={}
        def observed(native):
            row=probe(native);returned[native.object_id]=row
            return row
        garment.visibility_probe=observed
        before=deepcopy(evidence.rows)
        rows=garment.visibility()
        self.assertEqual([row['part']for row in rows],list(PARTS))
        self.assertEqual([row['hit_native_id']for row in rows],list(range(2000,2007)))
        self.assertEqual(evidence.rows,before)
        for row in rows:
            self.assertEqual(row,returned[row['hit_native_id']])
            self.assertIsNot(row,returned[row['hit_native_id']])
        # Older probes omitted the part label; their input rows must stay so.
        def legacy(native):
            row=probe(native);row.pop('part');returned[native.object_id]=row
            return row
        garment.visibility_probe=legacy
        self.assertEqual([row['part']for row in garment.visibility()],list(PARTS))
        self.assertTrue(all('part'not in row for row in returned.values()))
        self.assertEqual(evidence.rows,before)

    def test_representation_rejects_mismatched_part_with_valid_native_ID(self):
        evidence=self.activation()
        probe=make_visibility_probe(lambda:evidence,lambda:self.state,lambda:self.bindings)
        garment=NativeGarmentRepresentation.__new__(NativeGarmentRepresentation)
        garment.bindings={part:dict(native_object=SimpleNamespace(object_id=row['native_id']))
                          for part,row in self.bindings['parts'].items()}
        def mismatched(native):
            row=probe(native);row['part']='left_upper_arm'
            return row
        garment.visibility_probe=mismatched
        before=deepcopy(evidence.rows)
        with self.assertRaisesRegex(UnsupportedMotion,'part identity differs: torso'):
            garment.visibility()
        self.assertEqual(evidence.rows,before)

    def test_hash_or_ray_without_saved_pixels_is_blocked(self):
        for mutation in ('source','missing_raw'):
            after=deepcopy(self.after)
            if mutation=='source':after['measurement_source']='physical_ray'
            else:after['object_ids_npy']=str(self.folder/'absent.npy');after['object_ids_sha256']='a'*64
            with self.assertRaises(GarmentEvidenceBlocked):
                measure_activation([dict(before=self.before,after=after)],self.bindings)

    def test_pose_camera_and_capture_clock_must_match(self):
        for mutation in ('pose','camera','clock'):
            after=deepcopy(self.after);binding=deepcopy(self.bindings)
            if mutation=='pose':after['state']['human_joints'][0]=.3;binding['state']=deepcopy(after['state'])
            elif mutation=='camera':after['camera']['world'][0][3]=.3
            else:after['capture_time_after']=.2
            with self.assertRaises(GarmentEvidenceBlocked):
                measure_activation([dict(before=self.before,after=after)],binding)

    def test_ids_without_rgb_change_or_one_missing_part_is_blocked(self):
        unchanged=self.capture('unchanged',np.zeros_like(self.rgb),self.ids,self.state)
        missing=self.ids.copy();missing[missing==2006]=-1
        obscured=self.capture('obscured',self.rgb,missing,self.state)
        for after in (unchanged,obscured):
            with self.assertRaises(GarmentEvidenceBlocked):
                measure_activation([dict(before=self.before,after=after)],self.bindings)

    def test_invalid_array_or_duplicate_identity_or_bad_bone_fit_is_blocked(self):
        floating=self.capture('float_ids',self.rgb,self.ids.astype(float),self.state)
        with self.assertRaises(GarmentEvidenceBlocked):
            measure_activation([dict(before=self.before,after=floating)],self.bindings)
        for mutation in ('duplicate','bad_fit'):
            binding=deepcopy(self.bindings)
            if mutation=='duplicate':binding['parts']['torso']['native_id']=2001
            else:binding['parts']['torso']['actual_world'][0][3]=.3
            with self.assertRaises(GarmentEvidenceBlocked):
                measure_activation([dict(before=self.before,after=self.after)],binding)

    def test_current_pose_can_change_with_new_pixels_but_binding_identity_cannot(self):
        initial=self.activation();state=dict(self.state,tick=2,native_time_seconds=.2)
        state['human_world']=np.eye(4).tolist();state['human_world'][1][3]=.3
        binding=deepcopy(self.bindings);binding['state']=state
        view=self.capture('bed_current',self.rgb,self.ids,state)
        current=measure_current([view],binding,initial)
        self.assertEqual(current.receipt['activation_sha256'],initial.receipt['sha256'])
        binding['parts']['left_thigh']['bone_native_id']=9999
        with self.assertRaises(GarmentEvidenceBlocked):measure_current([view],binding,initial)

    def test_stale_callback_or_changed_part_transform_is_blocked(self):
        e=self.activation();state=deepcopy(self.state)
        probe=make_visibility_probe(lambda:e,lambda:state,lambda:self.bindings)
        state['tick']=2
        with self.assertRaises(GarmentEvidenceBlocked):probe(SimpleNamespace(object_id=2000))
        state['tick']=1
        self.bindings['parts']['torso']['actual_world'][0][3]=.3
        self.bindings['parts']['torso']['bone_world'][0][3]=.3
        with self.assertRaises(GarmentEvidenceBlocked):probe(SimpleNamespace(object_id=2000))

    def test_mutated_receipt_does_not_become_a_cached_true(self):
        e=self.activation();e.rows[2000]['views'][0]['visible_pixel_count']=999
        probe=make_visibility_probe(lambda:e,lambda:self.state,lambda:self.bindings)
        with self.assertRaises(GarmentEvidenceBlocked):probe(SimpleNamespace(object_id=2000))


if __name__=='__main__':unittest.main()
