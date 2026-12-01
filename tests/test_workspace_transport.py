import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import math

from household_state_bench.workspace_transport import distance_gate,nlerp_quaternion,robot_plan


class WorkspaceTransportTests(unittest.TestCase):
    def test_distance_gate_rejects_remote_force_grasp_and_release(self):
        self.assertAlmostEqual(distance_gate([0,0,0],[.06,0,0],.08),.06)
        for point in ([.081,0,0],[float('nan'),0,0]):
            with self.assertRaises((ValueError,RuntimeError)):distance_gate([0,0,0],point,.08)

    def test_antipodal_native_quaternion_interpolation_never_collapses(self):
        self.assertEqual(nlerp_quaternion([0,0,0,1],[0,0,0,-1],.5),[0,0,0,1])
        with self.assertRaises(ValueError):nlerp_quaternion([0,0,0,0],[0,0,0,0],.5)

    def fixture(self):
        import numpy as np
        class Actor:
            def __init__(self):self.q=np.zeros(3);self._fix_joint_values=None;self.params=SimpleNamespace(arm_init_params=np.zeros(3))
            @property
            def arm_joint_pos(self):return self.q.copy()
            @arm_joint_pos.setter
            def arm_joint_pos(self,values):self.q=np.asarray(values,dtype=float)
            @property
            def arm_joint_limits(self):return np.full(3,-1.),np.full(3,1.)
            def update(self):pass
            def ee_transform(self,index):return SimpleNamespace(translation=self.q.copy())
        a=Actor();events=[]
        return SimpleNamespace(np=np,actor=lambda uid:a,event=lambda name,**row:events.append((name,row))),a,events

    def test_native_FK_solver_endpoint_and_planning_restoration(self):
        w,a,events=self.fixture();plan=robot_plan(w,w.np.asarray([.4,.3,.2]))
        self.assertLessEqual(plan['endpoint_error_m'],.035)
        self.assertTrue(w.np.allclose(a.arm_joint_pos,[0,0,0]))
        self.assertTrue(w.np.all(plan['end']<=1.))
        self.assertEqual(events[-1][0],'native_robot_FK_plan_diagnostic')

    def test_unreachable_or_busy_arm_cannot_be_silently_corrected(self):
        w,a,events=self.fixture()
        with self.assertRaises(RuntimeError):robot_plan(w,w.np.asarray([2.,0,0]))
        self.assertTrue(w.np.allclose(a.arm_joint_pos,[0,0,0]))
        a._fix_joint_values=[0,0,0]
        with self.assertRaises(RuntimeError):robot_plan(w,w.np.asarray([.4,0,0]))

    def test_component_review_cannot_authorize_full_reference_or_changed_candidate(self):
        from test_workspace_inputs import temporary_directory
        repo=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('workspace_full_review_entry',repo/'scripts/run_workspace_reference.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with temporary_directory()as tmp:
            path=tmp/'review.json';path.write_text(json.dumps(dict(status='PASS',scope='layout_component')))
            with self.assertRaises(ValueError):module.full_reference_gate(path,hashlib.sha256(path.read_bytes()).hexdigest(),repo)
            pins={p:hashlib.sha256((repo/p).read_bytes()).hexdigest()for p in module.FULL_REVIEW_SOURCES}
            path.write_text(json.dumps(dict(status='PASS',scope='workspace_full_reference_source_and_candidate',source_sha256=pins)))
            module.full_reference_gate(path,hashlib.sha256(path.read_bytes()).hexdigest(),repo)
            pins['benchmark/scenarios/workspace_relocation_v2/definition.json']='0'*64
            path.write_text(json.dumps(dict(status='PASS',scope='workspace_full_reference_source_and_candidate',source_sha256=pins)))
            with self.assertRaises(ValueError):module.full_reference_gate(path,hashlib.sha256(path.read_bytes()).hexdigest(),repo)

    def test_prospective_all_yaw_mesh_envelopes_fit_without_offset_search(self):
        repo=Path(__file__).resolve().parents[1]
        assets={r['id']:r for r in json.loads((repo/'assets/workspace_relocation_v2.json').read_text())['assets']}
        candidate=json.loads((repo/'benchmark/scenarios/workspace_relocation_v2/definition.json').read_text())['prospective_layout_candidate']
        self.assertFalse(candidate['angle_radius_pose_search'])
        boxes={}
        for item,offset in candidate['anchors']['new_desk'].items():
            row=assets['laptop_open'if item=='laptop'else item];lo,hi=row['original_metric_mesh_bounds_xyz_m']
            radius=max(math.hypot(x,z)for x in(lo[0],hi[0])for z in(lo[2],hi[2]))
            boxes[item]=[offset[0]-radius,offset[1]-radius,offset[0]+radius,offset[1]+radius]
        for key,row in candidate['new_desk_context'].items():
            self.assertEqual(row['yaw_radians'],0.)
            lo,hi=assets[key]['original_metric_mesh_bounds_xyz_m'];x,z=row['offset_xz_m']
            boxes[key]=[x+lo[0],z+lo[2],x+hi[0],z+hi[2]]
        for key,(xmin,zmin,xmax,zmax)in boxes.items():
            self.assertGreaterEqual(xmin,-.700001,key);self.assertLessEqual(xmax,.700001,key)
            self.assertGreaterEqual(zmin,-.325001,key);self.assertLessEqual(zmax,.325001,key)
        keys=list(boxes)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                first,last=boxes[a],boxes[b]
                overlap=min(first[2],last[2])-max(first[0],last[0])>0 and min(first[3],last[3])-max(first[1],last[1])>0
                self.assertFalse(overlap,(a,b))


if __name__=='__main__':unittest.main()
