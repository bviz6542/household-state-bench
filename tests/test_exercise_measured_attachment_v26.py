"""Use the existing measured-native contract for the measured native offset."""
import unittest
from household_state_bench.exercise_reference_v2 import measured_attachment_inverse
from household_state_bench.exercise_motion import rigid_inverse as authored_inverse

class MeasuredAttachment(unittest.TestCase):
    def test_actual_r25_native_offset_retains_its_raw_precision(self):
        k=[[-.6842864406782989,-.1389142070198689,.7158554525697646,.0020734243413577103],
           [.7289862632771687,-.106013845480668,.6762649961904954,.0003474208712646032],
           [-.018052232162199155,.9846096911432309,.1738109223321663,.00024692193136388596],
           [0.,0.,0.,1.]]
        original=[row[:]for row in k];inverse=measured_attachment_inverse(k)
        self.assertEqual(k,original)  # No projection/normalization of native measurements.
        self.assertEqual(inverse[0][1],k[1][0])
        with self.assertRaises(ValueError):authored_inverse(k)
        bad=[row[:]for row in k];bad[0][0]*=1.001
        with self.assertRaises(ValueError):measured_attachment_inverse(bad)

if __name__=='__main__':unittest.main()
