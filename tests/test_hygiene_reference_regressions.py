"""Eight focused CPU regressions for the two full-source review findings.

Fake Python API modules/actors only; no SDK, Env, native pose or model is made.
The old15 test suite and actual evidence audits are intentionally not repeated.
"""
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from household_state_bench import hygiene_reference as reference


class ConstructorScopeRegression(unittest.TestCase):
    def test_mock_constructor_crosses_loaded_class_checks_before_walk_import(self):
        root=Path(__file__).resolve().parents[1]/'build';root.mkdir(exist_ok=True)
        folder=root/('hygiene_constructor_regression_'+uuid.uuid4().hex);folder.mkdir()
        names={'mobile_manipulator.py':'habitat.articulated_agents.mobile_manipulator',
            'robots/spot_robot.py':'habitat.articulated_agents.robots.spot_robot',
            'manipulator.py':'habitat.articulated_agents.manipulator',
            'articulated_agent_base.py':'habitat.articulated_agents.articulated_agent_base',
            'humanoids/kinematic_humanoid.py':'habitat.articulated_agents.humanoids.kinematic_humanoid',
            'humanoid_rearrange_controller.py':'habitat.articulated_agent_controllers.humanoid_rearrange_controller'}
        try:
            modules={};hashes={}
            for index,(key,name) in enumerate(names.items()):
                path=folder/(str(index)+'.py');path.write_text('CPU_API_FILE_FIXTURE_'+key)
                module=ModuleType(name);module.__file__=str(path);modules[name]=module
                hashes[key]=hashlib.sha256(path.read_bytes()).hexdigest()
            class FakeSpot:pass
            class FakeHuman:pass
            modules[names['robots/spot_robot.py']].SpotRobot=FakeSpot
            modules[names['humanoids/kinematic_humanoid.py']].KinematicHumanoid=FakeHuman
            actors=[FakeSpot(),FakeHuman()];records=[];walk=object()
            world=SimpleNamespace(flow=object(),actor=lambda uid:actors[uid],items={},repo=folder,env=object(),
                write=lambda name,value:records.append((name,value)))
            walker=ModuleType('cpu_hygiene_archived_walk');walker._controller=lambda env,uid:walk
            spec=SimpleNamespace(name='cpu_hygiene_archived_walk',loader=SimpleNamespace(exec_module=lambda module:None))
            robot={key:hashes[key] for key in reference.ROBOT_API_SOURCE_SHA256}
            human={key:hashes[key] for key in reference.HUMAN_API_SOURCE_SHA256}
            with patch.dict(reference.ROBOT_API_SOURCE_SHA256,robot),patch.dict(reference.HUMAN_API_SOURCE_SHA256,human),\
                 patch.dict(sys.modules,modules),patch.object(importlib,'import_module',side_effect=lambda name:modules[name]),\
                 patch.object(importlib.util,'spec_from_file_location',return_value=spec),patch.object(importlib.util,'module_from_spec',return_value=walker):
                instance=reference.HygieneReference(world,private_policy='oral_first_if_available',control_budget=10,
                    prerequisites=dict(kind='independent_actual_hygiene_prerequisites',status='PASS',CPU_FIXTURE_ONLY=True))
            self.assertIs(instance.walk,walk)
            self.assertEqual(records[0][0],'native_robot_api_loaded.json');self.assertEqual(len(records[0][1]),6)
        finally:
            sys.modules.pop('cpu_hygiene_archived_walk',None);shutil.rmtree(folder)


class FakeScalarArm:
    """Setter deliberately does not clamp, matching the reviewed SDK limit gap."""
    def __init__(self,start,low=0.,high=1.):
        self.q=np.asarray([start],dtype=float);self.low=np.asarray([low],dtype=float);self.high=np.asarray([high],dtype=float)
        self.writes=[]
    @property
    def arm_joint_pos(self):return self.q.copy()
    @arm_joint_pos.setter
    def arm_joint_pos(self,value):self.q=np.asarray(value,dtype=float).copy();self.writes.append(self.q.copy())
    @property
    def arm_joint_limits(self):return self.low.copy(),self.high.copy()
    def update(self):pass
    def ee_transform(self,index):return SimpleNamespace(translation=np.asarray([self.q[0],0.,0.]))


def driver(actor):
    result=reference.HygieneReference.__new__(reference.HygieneReference)
    result.w=SimpleNamespace(np=np,actor=lambda uid:actor);result.sync_held=lambda:None
    return result


class BoundedFKRegressions(unittest.TestCase):
    def assert_all_writes_in_range(self,actor):
        self.assertTrue(actor.writes)
        for value in actor.writes:
            self.assertTrue(np.isfinite(value).all());self.assertTrue(np.all(value>=actor.low));self.assertTrue(np.all(value<=actor.high))
    def test_upper_bound_probes_inward_and_all_reach_interpolations_are_bounded(self):
        actor=FakeScalarArm(1.);result=driver(actor);list(result.reach(0,[.5,0,0]))
        self.assert_all_writes_in_range(actor);self.assertLess(actor.writes[1][0],1.)
        self.assertLessEqual(abs(actor.q[0]-.5),reference.CONTROLS['fit_tolerance_m'])
    def test_lower_bound_probes_inward_with_correct_signed_derivative(self):
        actor=FakeScalarArm(0.);driver(actor).robot_fit([.5,0,0])
        self.assert_all_writes_in_range(actor);self.assertGreater(actor.writes[1][0],0.)
        self.assertLessEqual(abs(actor.q[0]-.5),reference.CONTROLS['fit_tolerance_m'])
    def test_fixed_joint_has_no_outward_probe_or_false_fit(self):
        self.assertIsNone(reference.finite_difference_probe(.25,.25,.25))
        actor=FakeScalarArm(.25,.25,.25)
        with self.assertRaisesRegex(RuntimeError,'No movable'):driver(actor).robot_fit([.7,0,0])
        self.assert_all_writes_in_range(actor);self.assertTrue(all(value[0]==.25 for value in actor.writes))
    def test_reversed_nonfinite_or_malformed_limits_reject_before_any_setter(self):
        for low,high in [(1.,0.),(np.nan,1.)]:
            actor=FakeScalarArm(.5,low,high)
            with self.assertRaises(RuntimeError):driver(actor).robot_fit([.7,0,0])
            self.assertEqual(actor.writes,[])
        actor=FakeScalarArm(.5);actor.low=np.asarray([[0.]])
        with self.assertRaises(RuntimeError):driver(actor).robot_fit([.7,0,0])
        self.assertEqual(actor.writes,[])
    def test_out_of_range_start_is_not_silently_clipped(self):
        for start in (-.01,1.01):
            actor=FakeScalarArm(start)
            with self.assertRaisesRegex(RuntimeError,'starts outside'):driver(actor).robot_fit([.5,0,0])
            self.assertEqual(actor.writes,[]);self.assertEqual(actor.q[0],start)
    def test_narrow_interval_uses_actual_one_sided_probe_denominator(self):
        current=.00075;probe,delta=reference.finite_difference_probe(current,0.,.001)
        self.assertGreaterEqual(probe,0.);self.assertLessEqual(probe,.001);self.assertLess(delta,0.)
        self.assertEqual(delta,probe-current);self.assertAlmostEqual((3*probe-3*current)/delta,3.)
    def test_every_direct_command_guard_rejects_invalid_proposals(self):
        actor=FakeScalarArm(.5);result=driver(actor)
        for value in ([1.001],[-.001],[np.nan],[[.5]]):
            with self.assertRaises(RuntimeError):result.command_robot_arm(value)
        self.assertEqual(actor.writes,[])


if __name__=='__main__':unittest.main()
