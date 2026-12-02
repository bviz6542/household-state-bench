"""One native-type-shaped snapshot regression; fixtures are not SDK proof."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.workspace_transition_state import content, digest, copy_typed


def init(self,vector,scalar=None):
    if type(vector) is type(self) and scalar is None:
        self.vector=np.asarray(vector.vector).copy();self.scalar=vector.scalar
    else:self.vector=np.asarray(vector);self.scalar=scalar

def refuse_array(self,*args,**kwargs):
    raise TypeError("float() argument must be a string or a real number, not '_magnum.Quaternion'")

Quaternion=type('Quaternion',(),{'__module__':'_magnum','__init__':init,'__array__':refuse_array})


class NativeQuaternionSnapshotBoundary(unittest.TestCase):
    def test_held_job_quaternion_roundtrip_and_numeric_identity_gates(self):
        sdk=types.ModuleType('magnum');sdk.Quaternion=Quaternion
        with patch.dict(sys.modules,{'magnum':sdk}):
            q=Quaternion([.1,-.2,.3],-.9)
            packet={0:{'key':'keyboard','grasp_rotation':q,'held':True}}
            encoded=content(q)
            self.assertEqual(encoded,dict(native_numeric_type='Quaternion',component_order='xyzw',
                values=dict(container='list',values=[.1,-.2,.3,-.9])))
            before=digest(packet);cloned=copy_typed(q)
            self.assertIsNot(cloned,q);self.assertEqual(content(cloned),encoded)
            q.scalar=-.8;self.assertNotEqual(digest(packet),before)
            q.scalar=-.9;self.assertEqual(digest(packet),before)
            opposite=Quaternion([-.1,.2,-.3],.9)
            self.assertNotEqual(digest(q),digest(opposite))
            Foreign=type('Quaternion',(),{'__module__':'_magnum','__init__':init})
            with self.assertRaisesRegex(ValueError,'Actual exported'):content(Foreign([0,0,0],1))
            for invalid in (Quaternion([0,0],1),Quaternion([0,float('nan'),0],1),Quaternion([0,0,0],float('inf'))):
                with self.assertRaises(ValueError):content(invalid)
            with self.assertRaises(ValueError):content(object())
            # Existing ordinary numeric/cache representation remains unchanged.
            self.assertEqual(content(np.array([1.,2.])),dict(array_dtype='float64',shape=[2],
                values=dict(container='list',values=[1.,2.])))


if __name__=='__main__':unittest.main()
