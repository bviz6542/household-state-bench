"""One-query diagnostic flush equivalence; CPU doubles, no native execution."""
import copy
import json
from types import SimpleNamespace as S
import unittest

from household_state_bench.hygiene_v2_native_scene import (
    EveningCareWorld, read_current_native_world_bounds,
)
from tests.test_hygiene_v2_native_scene import node


def fixture(fail_at=None):
    calls=[]
    def owned(name,low,high):
        n=node(low,high)
        def compute():
            calls.append(name)
            if name==fail_at:raise RuntimeError('CPU_FIXED_NODE_COMPUTE_FAILURE')
            return n.cumulative_bb
        n.compute_cumulative_bb=compute
        return n
    obj=S(object_id=42,handle='CPU_FIXED_BOUNDS',
          root_scene_node=owned('root',[0,0,0],[1,1,1]),
          visual_scene_nodes=[owned('first',[0,0,0],[2,1,1]),
                              owned('middle',[-1,0,0],[1,2,1]),
                              owned('last',[0,0,-1],[1,1,1])])
    return obj,calls


def prior():return [dict(native_id=17,status='BOUNDS_READ_COMPLETE',nodes=['preserved_prior'])]


def legacy_query(obj,history,writes):
    """Preserved prior persistence schedule around the unchanged real reader."""
    index=len(history);history.append({})
    def snapshot(row):
        history[index]=row;writes.append(copy.deepcopy(history))
    return read_current_native_world_bounds(obj,snapshot,'fixture')


def current_world(history,writes):
    w=EveningCareWorld.__new__(EveningCareWorld)
    w.np=S(asarray=lambda value,dtype:list(value));w.native_bounds_attempts=history
    w.write=lambda name,value:writes.append((name,copy.deepcopy(value)))
    return w


class BoundsDiagnosticIOTests(unittest.TestCase):
    def compare_query(self,fail_at=None):
        old_obj,old_calls=fixture(fail_at);new_obj,new_calls=fixture(fail_at)
        old_history,new_history=prior(),prior();old_writes=[];new_writes=[]
        w=current_world(new_history,new_writes)
        if fail_at:
            with self.assertRaisesRegex(RuntimeError,'CPU_FIXED_NODE_COMPUTE_FAILURE') as old_error:
                legacy_query(old_obj,old_history,old_writes)
            with self.assertRaisesRegex(RuntimeError,'CPU_FIXED_NODE_COMPUTE_FAILURE') as new_error:
                w.world_bounds(new_obj,logical_id='fixture')
            self.assertEqual(str(old_error.exception),str(new_error.exception))
        else:
            old_result=legacy_query(old_obj,old_history,old_writes)
            new_result=w.world_bounds(new_obj,logical_id='fixture')
            self.assertEqual(new_result,old_result)
        self.assertEqual(new_calls,old_calls)
        self.assertEqual(len(new_writes),1);self.assertGreater(len(old_writes),1)
        self.assertEqual(new_writes[0][0],'native_bounds_attempts.json')
        self.assertEqual(new_history,old_history)
        # Same serialization contract, not only a subset of measured fields.
        self.assertEqual(json.dumps(new_writes[0][1],indent=2,allow_nan=False),
                         json.dumps(old_writes[-1],indent=2,allow_nan=False))
        return new_history,new_calls,len(old_writes)

    def test_success_keeps_all_actual_nodes_and_bytes_with_one_history_write(self):
        history,calls,old_writes=self.compare_query()
        self.assertEqual(calls,['root','first','middle','last'])
        self.assertEqual(old_writes,19)  # 4/node + start/visual metadata/finish.
        self.assertEqual(history[-1]['status'],'BOUNDS_READ_COMPLETE')
        self.assertEqual(history[-1]['actual_world_bounds_min'],[-1.,0.,-1.])

    def test_middle_failure_keeps_exact_measured_prefix_and_exception(self):
        history,calls,unused=self.compare_query('middle')
        self.assertEqual(calls,['root','first','middle'])
        self.assertEqual(history[-1]['status'],'BOUNDS_READ_ERROR')
        self.assertEqual([n['visual_index'] for n in history[-1]['nodes']],[None,0,1])
        self.assertEqual(history[-1]['nodes'][-1]['status'],'READ_STARTED')
        self.assertNotIn('computed_range',history[-1]['nodes'][-1])
        self.assertNotIn('actual_world_bounds_min',history[-1])

    def test_first_node_failure_keeps_prior_attempt_and_unfabricated_bounds(self):
        history,calls,unused=self.compare_query('root')
        self.assertEqual(calls,['root']);self.assertEqual(history[0],prior()[0])
        self.assertEqual(len(history[-1]['nodes']),1)
        self.assertNotIn('actual_world_bounds_max',history[-1])

    def test_distinct_queries_flush_in_original_attempt_order(self):
        writes=[];w=current_world([],writes)
        for uid in (42,43):
            obj,unused=fixture();obj.object_id=uid
            w.world_bounds(obj,logical_id='fixture_'+str(uid))
        self.assertEqual(len(writes),2)
        self.assertEqual([r['native_id'] for r in writes[-1][1]],[42,43])
        self.assertEqual([r['logical_id'] for r in writes[-1][1]],['fixture_42','fixture_43'])


if __name__=='__main__':unittest.main()
