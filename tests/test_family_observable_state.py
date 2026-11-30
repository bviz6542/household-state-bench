"""Synthetic wrapper tests; no native, GPU, vision or policy result is claimed."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from household_state_bench.family_observable_state import native_current_state_facts
from household_state_bench.family_visualization import make_model_inputs

ROOT=Path(__file__).resolve().parents[1]


class Poison:
    def __getattr__(self, key):
        raise AssertionError('Private/semantic state must not be read: '+key)


class ReleasedGrasp:
    is_grasped=False
    @property
    def snap_idx(self):raise AssertionError('Released grasp has no current held object')


class ActualWorld:
    def __getattribute__(self,key):
        if key in ('flow','_active_bag','input_slots','private_policy','members','packed','jobs','history','next_target','evaluator'):
            raise AssertionError('Private world attribute must not be read: '+key)
        return object.__getattribute__(self,key)
    def __init__(self):
        self.items={'backpack':SimpleNamespace(object_id=11,translation=[1.,.8,2.]),
                    'conditioner_tube':SimpleNamespace(object_id=12,translation=[2.,1.1,3.]),
                    'reading_book':SimpleNamespace(object_id=13,translation=[9.,.5,8.]),
                    'boxed_cleanser':SimpleNamespace(object_id=14,translation=[0.,-1001.,0.]),
                    'suitcase':SimpleNamespace(object_id=15,translation=[4.,.8,5.])}
        self.grasps={0:SimpleNamespace(is_grasped=True,snap_idx=12),1:SimpleNamespace(is_grasped=True,snap_idx=13)}
        self.supports={('backpack','work'):True,('suitcase','completed'):True}
        self.queries=[]
        self.flow=Poison();self._active_bag=Poison();self.input_slots=Poison()
        self.private_policy=Poison();self.members=Poison();self.packed=Poison()
        self.jobs=Poison();self.history=Poison();self.next_target=Poison();self.evaluator=Poison()
    def grasp(self,uid):return self.grasps[uid]
    def supported(self,key,surface):
        self.queries.append((key,surface))
        if key=='boxed_cleanser':raise AssertionError('Do not query semantic support for a hidden representation')
        return self.supports.get((key,surface),False)
    def __getattr__(self,key):raise AssertionError('Undeclared world API read: '+key)


class NativeCurrentStateFactsTests(unittest.TestCase):
    def test_actual_transforms_native_support_and_grasp_ids_only(self):
        world=ActualWorld();positions={key:list(obj.translation)for key,obj in world.items.items()}
        result=native_current_state_facts(world);rows={row['id']:row for row in result['current_objects']}
        self.assertEqual(rows['backpack'],dict(id='backpack',position=[1.,.8,2.],support='pack_station',held_by=None))
        self.assertEqual(rows['suitcase']['support'],'ready_station')
        self.assertEqual(rows['conditioner_tube']['held_by'],'robot')
        self.assertEqual(rows['reading_book']['held_by'],'human')
        self.assertIsNone(rows['conditioner_tube']['support'])
        self.assertEqual(positions,{key:list(obj.translation)for key,obj in world.items.items()})
        self.assertFalse(result['provenance']['vision_derived']);self.assertTrue(result['provenance']['privileged_current_state'])
        self.assertFalse(result['provenance']['workflow_or_evaluator_state_read'])

    def test_hidden_objects_and_semantic_or_future_fields_are_absent(self):
        result=native_current_state_facts(ActualWorld())
        self.assertNotIn('boxed_cleanser',json.dumps(result))
        for row in result['current_objects']:
            self.assertEqual(set(row),{'id','position','support','held_by'})
            for field in ('inside','packed_count','ready','next_action','bag_assignment','active_bag'):
                self.assertNotIn(field,row)
        self.assertFalse(result['provenance']['semantic_membership_included'])
        self.assertFalse(result['provenance']['suggested_actions_included'])

    def test_actual_native_changes_are_reflected_without_history_or_policy(self):
        world=ActualWorld();first=native_current_state_facts(world)
        world.items['backpack'].translation=[7.,.9,8.]
        world.supports[('backpack','work')]=False;world.supports[('backpack','completed')]=True
        world.grasps={0:ReleasedGrasp(),1:ReleasedGrasp()}
        second=native_current_state_facts(world)
        row=next(row for row in second['current_objects']if row['id']=='backpack')
        self.assertEqual(row['position'],[7.,.9,8.]);self.assertEqual(row['support'],'ready_station')
        self.assertTrue(all(row['held_by']is None for row in second['current_objects']))
        self.assertNotEqual(first['current_objects'],second['current_objects'])

    def test_current_rows_fit_public_whitelist_but_provenance_stays_separate(self):
        from PIL import Image
        result=native_current_state_facts(ActualWorld())
        current=dict(tick=1,native_time_seconds=.1,current_objects=result['current_objects'])
        views={name:Image.new('RGB',(64,64))for name in ('bird','human','robot')}
        self.assertEqual(make_model_inputs(views,current)['public_current']['current_objects'],result['current_objects'])
        with self.assertRaises(ValueError):make_model_inputs(views,{**current,'native_state_provenance':result['provenance']})

    def test_invalid_native_position_or_conflicting_ownership_fails_instead_of_guessing(self):
        world=ActualWorld();world.items['backpack'].translation=[float('nan'),0.,0.]
        with self.assertRaisesRegex(ValueError,'finite'):native_current_state_facts(world)
        world=ActualWorld();world.grasps[1].snap_idx=12
        with self.assertRaisesRegex(ValueError,'exclusive'):native_current_state_facts(world)

    def test_python39_source_has_no_native_model_or_simulator_imports(self):
        tree=ast.parse((ROOT/'src/household_state_bench/family_observable_state.py').read_text(encoding='utf-8'),feature_version=(3,9))
        imports=[node.names[0].name for node in ast.walk(tree)if isinstance(node,ast.Import)]
        self.assertEqual(imports,['math'])


if __name__=='__main__':unittest.main()
