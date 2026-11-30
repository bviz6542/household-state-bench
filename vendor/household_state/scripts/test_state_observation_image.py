"""Regression tests for the privileged-information boundary in model captions."""
from copy import deepcopy
import unittest
import numpy as np

from state_observation_image import compose, factual_caption_lines, factual_state


class ObservationBoundary(unittest.TestCase):
    def setUp(self):
        self.task = dict(objects=[dict(id="cup", name_en="cup"), dict(id="bin_1", name_en="blue bin")],
                         containers=[dict(id="bin_1", slots=[1, 2, 3])],
                         destinations=[dict(id="table_10", name_en="coffee table")])
        self.state = dict(t=20, objects=[dict(id="cup", position=[-8, 1, 0], support_ids=["table_10"], held_by=None, container_id=None),
                                         dict(id="bin_1", position=[-6, 1, 0], support_ids=["table_10"], held_by=None, container_id=None)],
                          agents=[dict(uid=0, base_position=[-12, 0, -4], held_object_id=None),
                                  dict(uid=1, base_position=[-10, 0, -3], held_object_id=None)],
                          containers=[dict(id="bin_1", contents=[], support_ids=["table_10"])])
        self.bird = np.full((806, 960, 3), 93, dtype=np.uint8)
        self.actors = np.full((288, 768, 3), 137, dtype=np.uint8)

    def test_future_plan_goal_scores_and_gt_never_change_pixels(self):
        expected = compose(self.bird, self.actors, self.state, self.task)
        task, state = deepcopy(self.task), deepcopy(self.state)
        task.update(goals=[dict(label="SECRET TARGET")], human_plan=["SECRET FUTURE ACTION"], reference=["SECRET"])
        state.update(goal_flags=[True, False], complementary_gt=["SECRET NEXT ACTION"], score=999, future_action="SECRET")
        self.assertTrue(np.array_equal(expected, compose(self.bird, self.actors, state, task)))
        self.assertNotIn("SECRET", str(factual_state(state, task)))

    def test_current_holding_overrides_stale_support_caption(self):
        self.state["objects"][0]["held_by"] = 1
        line = factual_caption_lines(self.state, self.task)[0]
        self.assertIn("held by human", line)
        self.assertNotIn("on table_10", line)

    def test_true_container_membership_is_explicit_and_registry_preserves_name(self):
        self.state["objects"][0]["container_id"] = "bin_1"
        self.state["containers"][0]["contents"] = ["cup"]
        lines = factual_caption_lines(self.state, self.task)
        self.assertIn("inside bin_1", lines[0])
        self.assertTrue(any("bin_1 contents: cup" in row for row in lines))
        self.assertTrue(any("bin_1 (blue bin)" in row for row in lines))

    def test_snapshot_is_not_modified_by_annotation(self):
        before = deepcopy(self.state)
        compose(self.bird, self.actors, self.state, self.task)
        self.assertEqual(before, self.state)


if __name__ == "__main__":
    unittest.main()
