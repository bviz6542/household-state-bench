"""Hygiene wrapper rejects candidate-only or invalid-marker common results."""
import unittest
from unittest.mock import patch
from household_state_bench.hygiene_frames import measure_native_frame,FrameBindingError


class HygieneFrameWrapperTests(unittest.TestCase):
    def test_candidate_only_result_preserves_raw_and_refuses_tool(self):
        raw=dict(status='UNIQUE_BOUNDS_CONSISTENT_CANDIDATE',FRAME_BOUND=False,anchor_ready=False,candidates=[{'CPU_DOUBLE':True}])
        with patch('household_state_bench.hygiene_frames.measure_native_mesh_frame',return_value=raw):
            with self.assertRaises(FrameBindingError) as error:measure_native_frame(object(),b'CPU_DOUBLE')
        self.assertIs(error.exception.diagnostics,raw)
    def test_frame_without_validated_authored_marker_refuses_tool(self):
        raw=dict(status='FRAME_BOUND',FRAME_BOUND=True,anchor_ready=False,anchor_errors=['tip outside'])
        with patch('household_state_bench.hygiene_frames.measure_native_mesh_frame',return_value=raw):
            with self.assertRaises(FrameBindingError):
                measure_native_frame(object(),b'CPU_DOUBLE',anchors={'tip':[0,1,0]})
    def test_injected_frame_flags_or_markerless_fixture_cannot_fabricate_live_authority(self):
        for anchors,ready in [({'tip':[0,0,0]},True),({'tip':None},False)]:
            raw=dict(status='FRAME_BOUND',FRAME_BOUND=True,anchor_ready=ready)
            with patch('household_state_bench.hygiene_frames.measure_native_mesh_frame',return_value=raw):
                with self.assertRaises(FrameBindingError):measure_native_frame(object(),b'CPU_DOUBLE',anchors=anchors)


if __name__=='__main__':unittest.main()
