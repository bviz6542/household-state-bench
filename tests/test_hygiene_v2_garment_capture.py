"""CPU SDK-shaped capture boundaries, not actual sensors/native validation."""
from copy import deepcopy
from enum import IntEnum
from types import SimpleNamespace
import unittest

from household_state_bench.hygiene_v2_garment_capture import (
    PARTS, GarmentEvidenceBlocked, configure_object_id_spec,
    read_owned_object_id_witness, _OwnedPairCamera, CaptureBoundGarment, NativeGarmentCapture, _rows, resolve_bone_native_id)


Target=IntEnum('SemanticSensorTarget',{'SEMANTIC_ID':1,'OBJECT_ID':2})
Target.__module__='habitat_sim._ext.habitat_sim_bindings'  # Explicit CPU-shaped enum, no SDK import.


class GarmentCaptureTests(unittest.TestCase):
    def test_bone_native_object_id_is_read_from_link_mapping_not_index(self):
        self.assertEqual(resolve_bone_native_id({1007:7,1008:8},7,1007),1007)
        self.assertNotEqual(resolve_bone_native_id({1007:7},7),7)

    def test_changed_or_ambiguous_actual_bone_mapping_blocks(self):
        with self.assertRaises(GarmentEvidenceBlocked):resolve_bone_native_id({1008:7},7,1007)
        with self.assertRaises(GarmentEvidenceBlocked):resolve_bone_native_id({1007:7,1008:7},7,1007)

    def test_callable_native_camera_transform_is_read_once(self):
        calls=[]
        def actual_method():
            calls.append('read')
            return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[2,3,4,1]]
        self.assertEqual(_rows(actual_method),[[1.,0.,0.,2.],[0.,1.,0.,3.],[0.,0.,1.,4.],[0.,0.,0.,1.]])
        self.assertEqual(calls,['read'])

    def bindings(self):
        return {p:dict(native_object=SimpleNamespace(object_id=2000+i,handle='CPU_fake_'+p,
                    visual_scene_nodes=[SimpleNamespace(object_semantic_id=2000+i)])) for i,p in enumerate(PARTS)}

    def test_actual_property_enum_setter_requires_exact_readback(self):
        spec=SimpleNamespace(semantic_target=Target.SEMANTIC_ID)
        configure_object_id_spec(spec);self.assertEqual(spec.semantic_target,Target.OBJECT_ID)
        class IgnoreSetter:
            @property
            def semantic_target(self):return Target.SEMANTIC_ID
            @semantic_target.setter
            def semantic_target(self,value):pass
        with self.assertRaises(GarmentEvidenceBlocked):configure_object_id_spec(IgnoreSetter())
        with self.assertRaises(GarmentEvidenceBlocked):configure_object_id_spec(SimpleNamespace(semantic_target=0))

    def test_native_owned_visual_nodes_require_identity_without_remapping(self):
        b=self.bindings();rows=read_owned_object_id_witness(b)
        self.assertEqual(len(rows),7);self.assertTrue(all(r['mapping']=='IDENTITY_ACTUAL_NODE_READBACK' for r in rows))
        b['torso']['native_object'].visual_scene_nodes[0].object_semantic_id=999
        with self.assertRaises(GarmentEvidenceBlocked):read_owned_object_id_witness(b)

    def test_colliding_or_missing_native_visual_ids_block(self):
        b=self.bindings();b['torso']['native_object'].object_id=2001
        with self.assertRaises(GarmentEvidenceBlocked):read_owned_object_id_witness(b)
        b=self.bindings();b['torso']['native_object'].visual_scene_nodes=[]
        with self.assertRaises(GarmentEvidenceBlocked):read_owned_object_id_witness(b)

    def test_cleanup_only_removes_actual_owned_tail_camera(self):
        closed=[];agent=SimpleNamespace(close=lambda:closed.append('owned'))
        sim=SimpleNamespace(agents=[object(),agent],_Simulator__sensors=[{},{}])
        camera=_OwnedPairCamera.__new__(_OwnedPairCamera);camera.w=SimpleNamespace(sim=sim);camera.agent=agent;camera.agent_id=1
        camera.close();self.assertEqual(closed,['owned']);self.assertEqual(len(sim.agents),1)

    def test_cleanup_refuses_any_foreign_agent_or_shifted_owner(self):
        closed=[];agent=SimpleNamespace(close=lambda:closed.append('owned'))
        sim=SimpleNamespace(agents=[object(),agent,object()],_Simulator__sensors=[{},{},{}])
        camera=_OwnedPairCamera.__new__(_OwnedPairCamera);camera.w=SimpleNamespace(sim=sim);camera.agent=agent;camera.agent_id=1
        with self.assertRaises(GarmentEvidenceBlocked):camera.close()
        self.assertEqual(closed,[]);self.assertEqual(len(sim.agents),3)

    def test_wrapper_captures_before_actual_representation_mutation(self):
        events=[];bindings=self.bindings()
        class Representation:
            def __init__(self):self.bindings=bindings;self.active=False
            def activate(self,*a,**kw):events.append('activate');self.active=True;return 'ACK'
        rep=Representation();capture=SimpleNamespace(bindings=bindings,visibility_probe=lambda obj:None,
                before_activation=lambda:events.append('capture_before'))
        wrapped=NativeGarmentCapture.install_into(capture,rep)
        self.assertEqual(wrapped.activate('night_clothes_bundle'),'ACK')
        self.assertEqual(events,['capture_before','activate']);self.assertTrue(wrapped.active)
        other=SimpleNamespace(bindings=deepcopy(bindings),visibility_probe=lambda obj:None)
        with self.assertRaises(GarmentEvidenceBlocked):CaptureBoundGarment(rep,other)


if __name__=='__main__':unittest.main()
