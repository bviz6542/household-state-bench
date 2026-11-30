"""Structural declaration tests; no root-package import, native runtime or policy."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "benchmark/scenarios/family_travel_packing_v2/private/human_variations.json"
SPEC = importlib.util.spec_from_file_location(
    "family_travel_variation_declarations", ROOT / "src/household_state_bench/human_variations.py")
VARIATIONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VARIATIONS)


class FamilyTravelVariations(unittest.TestCase):
    def setUp(self):
        self.declaration = VARIATIONS.load_variations(SOURCE)

    def test_actual_file_has_eight_complete_distinct_bag_and_item_orders(self):
        report = VARIATIONS.validate_variations(self.declaration)
        self.assertEqual(report["executed_actions_claimed"], 0)
        policies = self.declaration["policies"]
        self.assertEqual(len(policies), 8)
        self.assertEqual(len({tuple(p["bag_order"]) for p in policies}), 8)
        expected = {item: bag for bag, items in VARIATIONS.BAG_MEMBERSHIP.items() for item in items}
        for policy in policies:
            self.assertEqual(len(policy["pack_intents"]), 12)
            self.assertEqual({i["item_id"]: i["bag_id"] for i in policy["pack_intents"]}, expected)
        for bag in VARIATIONS.BAG_MEMBERSHIP:
            orders = {tuple(i["item_id"] for i in p["pack_intents"] if i["bag_id"] == bag) for p in policies}
            self.assertGreater(len(orders), 1)

    def test_wrong_bag_rejected_even_with_valid_item(self):
        self.declaration["policies"][0]["pack_intents"][0]["bag_id"] = "suitcase"
        with self.assertRaisesRegex(ValueError, "correct bag"):
            VARIATIONS.validate_variations(self.declaration)

    def test_missing_duplicate_unknown_and_completion_label_intents_rejected(self):
        edits = (
            lambda p: p["pack_intents"].pop(),
            lambda p: p["pack_intents"].__setitem__(1, deepcopy(p["pack_intents"][0])),
            lambda p: p["pack_intents"][0].update(item_id="unlisted_object"),
            lambda p: p["pack_intents"][0].update(done=True),
            lambda p: p["pack_intents"][0].update(intent="TELEPORT_ITEM"),
        )
        for edit in edits:
            changed = deepcopy(self.declaration)
            edit(changed["policies"][0])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                VARIATIONS.validate_variations(changed)

    def test_duplicate_policy_id_or_order_and_mismatched_bag_order_rejected(self):
        edits = (
            lambda p: p[1].update(variant_id=p[0]["variant_id"]),
            lambda p: p.__setitem__(1, deepcopy(p[0])),
            lambda p: p[0]["bag_order"].reverse(),
        )
        for edit in edits:
            changed = deepcopy(self.declaration)
            edit(changed["policies"])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                VARIATIONS.validate_variations(changed)

    def test_runtime_gates_logs_and_pending_status_cannot_be_relaxed(self):
        edits = (
            lambda d: d.update(native_ready=True),
            lambda d: d.update(status="executed"),
            lambda d: d.update(runtime_implementation_status="READY"),
            lambda d: d.update(evaluation_partition="held_out_test"),
            lambda d: d["runtime_semantics"].update(object_teleportation_allowed=True),
            lambda d: d["runtime_semantics"].update(intent_label_counts_as_done=True),
            lambda d: d["runtime_semantics"].update(success_evidence="timer_only"),
            lambda d: d["runtime_semantics"].update(next_item_gate="item_anywhere"),
            lambda d: d["runtime_semantics"].update(missing_bag_behavior="continue"),
            lambda d: d["runtime_semantics"].update(missing_work_pose_behavior="continue"),
            lambda d: d["runtime_semantics"].update(actual_sequence_and_wait_log="copy_intents"),
            lambda d: d["runtime_semantics"].update(timing_status="six_seconds_ready"),
            lambda d: d["runtime_semantics"].update(seated_work_pose_runtime_status="READY"),
        )
        for edit in edits:
            changed = deepcopy(self.declaration)
            edit(changed)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                VARIATIONS.validate_variations(changed)

    def test_public_facts_and_static_actions_allowed_but_private_nested_fields_rejected(self):
        self.assertLessEqual(set(self.declaration["runtime_semantics"]["excluded_from_model_inputs_and_captions"]),
                             VARIATIONS.PRIVATE_INPUT_KEYS)
        public = {"caption": "A reading_book is released on the pack station.",
                  "options": ["PACK_ITEM reading_book backpack", "WAIT"], "feedback": {"actual_result": "waiting"}}
        before = deepcopy(public)
        VARIATIONS.assert_public_variation_free(public, self.declaration)
        self.assertEqual(public, before)
        for key in VARIATIONS.PRIVATE_INPUT_KEYS:
            with self.subTest(key=key), self.assertRaises(ValueError):
                VARIATIONS.assert_public_variation_free({"nested": [{key: []}]}, self.declaration)

    def test_private_id_is_rejected_inside_caption_string(self):
        variant_id = self.declaration["policies"][0]["variant_id"]
        with self.assertRaisesRegex(ValueError, "variant ID"):
            VARIATIONS.assert_public_variation_free({"caption": "Selected " + variant_id}, self.declaration)


if __name__ == "__main__":
    unittest.main()
