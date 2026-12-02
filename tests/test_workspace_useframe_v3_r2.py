"""One fixed80 regression; no SDK/native/old suite execution."""
import ast
import inspect
import textwrap
import unittest
from pathlib import Path

import numpy as np

from household_state_bench.workspace_useframe_v3_r2 import absolute_path_fixed80, WorkspaceUseFrameWorld
from household_state_bench.workspace_transition_world import WorkspaceTransitionWorld
from household_state_bench.workspace_transitions import absolute_path, check_interval, LIMITS


class Fixed80Boundary(unittest.TestCase):
    def test_predeclared80_preserves_gates_absolute_frames_and_original_plan_contract(self):
        I = np.eye(4)
        first = dict(F=I.tolist(), B=I.tolist(), C=I.tolist(), q=[0., 0., 0., 1.],
                     hands={'left':[0.,0.,0.], 'right':[1.,0.,0.]},
                     feet={'left':[0.,0.,0.], 'right':[.2,0.,0.]})
        last = dict(first)
        F = I.copy(); F[0,3] = .1
        last['F'] = F.tolist(); last['hands'] = {'left':[.4,0.,0.], 'right':[1.4,0.,0.]}
        groups = [dict(offset=0, count=4)]
        self.assertEqual(absolute_path(first,last,groups)['N'],8)
        p = absolute_path_fixed80(first,last,groups)
        self.assertEqual((p['N'],len(p['states'])),(80,81))
        self.assertEqual([s['barrier'] for s in p['states']].count(True),1)
        self.assertEqual((p['states'][0]['alpha'],p['states'][79]['alpha'],p['states'][80]['alpha']),(0.,1.,1.))
        np.testing.assert_array_equal(p['states'][0]['F'],first['F'])
        np.testing.assert_array_equal(p['states'][79]['F'],last['F'])
        for s in p['states']:
            np.testing.assert_allclose(np.asarray(s['B'])@np.linalg.inv(s['C'])@np.asarray(s['O']),s['F'],atol=1e-12)
        bad = dict(first, hands={'left':[.081,0.,0.],'right':[1.081,0.,0.]})
        with self.assertRaises(RuntimeError): check_interval(first,bad,groups)
        self.assertEqual(LIMITS,dict(root_translation=.12,root_rotation=.15,joint_rotation=.20,EE=.08,foot=.12))
        # The task override is exactly the original snapshot/restoration/ACK method,
        # with only its path-constructor identifier changed; no gate disappears.
        a = ast.parse(textwrap.dedent(inspect.getsource(WorkspaceTransitionWorld._plan)))
        b = ast.parse(textwrap.dedent(inspect.getsource(WorkspaceUseFrameWorld._plan)))
        # Every original call remains, including snapshot.restore/check_interval;
        # only fixed80 path and additional wrapper keepalive diagnostics differ.
        calls = lambda tree: [ast.dump(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
        bcalls = calls(b)
        for name in calls(a):
            expected = name.replace("id='absolute_path'", "id='absolute_path_fixed80'")
            self.assertGreaterEqual(bcalls.count(expected),calls(a).count(name))
        method = inspect.getsource(WorkspaceUseFrameWorld._plan)
        self.assertIn('snapshot._sensor_node_keepalive = pin_nodes',method)
        self.assertNotIn('class PlanningSnapshot',method)
        for relative in ('src/household_state_bench/workspace_useframe_v3_r2.py','scripts/run_workspace_useframe_v3_r2.py'):
            ast.parse((Path(__file__).resolve().parents[1]/relative).read_text(),feature_version=(3,9))


if __name__=='__main__': unittest.main()
