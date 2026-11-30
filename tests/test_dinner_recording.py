"""Regression: still snapshots must not create phantom encoded video frames."""
import json
from pathlib import Path
from contextlib import nullcontext
import uuid
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class DinnerRecordingTests(unittest.TestCase):
    def test_still_capture_does_not_consume_a_video_frame_id(self):
        from PIL import Image
        from household_state_bench.dinner_visualization import DinnerRecorder
        flow = SimpleNamespace(washing_object=None, chopping_object=None, cooking=False,
            washed=set(), chopped=set(), locations={}, meal_ready=False, meal_served=False)
        sim = SimpleNamespace(get_world_time=lambda: 0.)
        capture = dict(frames={k: Image.new('RGB', (100, 100)) for k in ('bird', 'human', 'robot')},
                       cameras={k: {} for k in ('bird', 'human', 'robot')}, visualizers={}, projected_labels=[])
        temp_root = Path(__file__).resolve().parents[1] / 'build/test-dinner-recording'
        temp_root.mkdir(parents=True, exist_ok=True)
        output = temp_root / uuid.uuid4().hex
        output.mkdir()
        with nullcontext(output) as directory:
            recorder = DinnerRecorder(sim, {}, {}, flow, directory, directory,
                                      ingredients=(), settings=(), containers={})
            recorder.actor = lambda uid: {}
            with patch('household_state_bench.family_visualization.capture_native_views', return_value=capture), \
                 patch('household_state_bench.family_visualization.compose_frame', return_value=Image.new('RGB', (1600, 1200))):
                recorder.capture(tick=0, record=False)
                self.assertEqual(recorder.frame_id, 0)
                self.assertEqual(recorder.records, [])
                recorder.capture(tick=0, record=True)
                recorder.capture(tick=0, record=False)
            recorder.close()
            rows = [json.loads(x) for x in (Path(directory) / 'frame_metadata.jsonl').read_text().splitlines()]
            self.assertEqual([x['frame_id'] for x in rows], [0])
            self.assertEqual(len(recorder.records), 1)


if __name__ == '__main__':
    unittest.main()
