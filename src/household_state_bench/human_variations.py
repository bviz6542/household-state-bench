"""Validate private authored human intent examples; this module runs no policy.

The declarations describe prospective packing orders.  They are not native
trajectories, demonstrated actions, or train/test partitions.  Public-input
checking is structural and does not certify arbitrary natural-language captions.
"""
import json
from pathlib import Path


BAG_MEMBERSHIP = {
    "backpack": ("reading_book", "crayons", "handheld_game"),
    "suitcase": ("hat", "hand_towel", "sneaker"),
    "lunch_cooler": ("snack_cup", "chocolate_bar", "raisin_chocolate"),
    "toiletry_bag": ("conditioner_tube", "boxed_cleanser", "boxed_moisturizer"),
}
PRIVATE_INPUT_KEYS = frozenset({
    "human_variations", "human_plan", "private_human_plan", "human_future_actions",
    "selected_human_policy", "selected_policy", "selected_variant_id", "variant_id", "policy_id",
    "expected_future_action", "expected_future_actions", "next_human_action",
    "next_human_actions", "pack_intents", "remaining_intents", "bag_order",
})


def load_variations(path):
    """Load and validate an explicit JSON path, without importing native code."""
    declaration = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_variations(declaration)
    return declaration


def validate_variations(declaration):
    """Fail closed on wrong bags, missing/repeated items, or premature claims."""
    if not isinstance(declaration, dict):
        raise ValueError("Expected a declaration object")
    if declaration.get("schema_version") != 1:
        raise ValueError("Unsupported human variation schema")
    if declaration.get("scenario_id") != "family_travel_packing_v2":
        raise ValueError("Unexpected scenario_id")
    if declaration.get("status") != "authored_examples_not_executed":
        raise ValueError("Examples must not claim executed behavior")
    if declaration.get("native_ready") is not False:
        raise ValueError("Native readiness is pending")
    if declaration.get("runtime_implementation_status") != "PENDING":
        raise ValueError("Runtime implementation is pending")
    expected = {bag: list(items) for bag, items in BAG_MEMBERSHIP.items()}
    if declaration.get("bag_membership") != expected:
        raise ValueError("The exact four-bag/twelve-item mapping changed")
    if declaration.get("evaluation_partition") != "none; eight illustrative examples only":
        raise ValueError("No train/test/held-out evaluation is established")
    semantics = declaration.get("runtime_semantics", {})
    required = {
        "selected_policy_storage": "private_runner_state_only",
        "actual_sequence_and_wait_log": "observed_execution_only_separate_from_intents",
        "next_item_gate": "next_intended_item_released_at_pack_station",
        "missing_bag_behavior": "block_and_log_actual_wait",
        "missing_work_pose_behavior": "block_and_log_actual_wait",
        "success_evidence": "verified_current_native_state_not_elapsed_timer",
        "object_teleportation_allowed": False,
        "intent_label_counts_as_done": False,
        "timing_status": "PENDING",
        "seated_work_pose_runtime_status": "PENDING",
    }
    if any(semantics.get(key) != value for key, value in required.items()):
        raise ValueError("Private execution/logging gates must remain explicit")
    if set(semantics.get("excluded_from_model_inputs_and_captions", [])) != {
        "variant_id", "selected_policy", "expected_future_actions", "remaining_intents",
    }:
        raise ValueError("Private future plans must be excluded from model inputs/captions")
    policies = declaration.get("policies")
    if not isinstance(policies, list) or len(policies) != 8:
        raise ValueError("Expected exactly eight illustrative policies")
    item_bag = {item: bag for bag, items in BAG_MEMBERSHIP.items() for item in items}
    ids, bag_orders, sequences = set(), set(), set()
    within_orders = {bag: set() for bag in BAG_MEMBERSHIP}
    for policy in policies:
        if not isinstance(policy, dict) or set(policy) != {"variant_id", "bag_order", "pack_intents"}:
            raise ValueError("Policy must contain only private ID, bag order and pack intents")
        variant_id = policy["variant_id"]
        if not isinstance(variant_id, str) or not variant_id or variant_id in ids:
            raise ValueError("Policy IDs must be nonempty and unique")
        ids.add(variant_id)
        order = policy["bag_order"]
        if not isinstance(order, list) or len(order) != 4 or set(order) != set(BAG_MEMBERSHIP):
            raise ValueError("Each bag appears once in bag_order")
        if tuple(order) in bag_orders:
            raise ValueError("Bag orders must be distinct")
        bag_orders.add(tuple(order))
        intents = policy["pack_intents"]
        if not isinstance(intents, list) or len(intents) != 12:
            raise ValueError("Each policy requires twelve PACK_ITEM intents")
        seen, actual_bags, actual_items = set(), [], []
        for intent in intents:
            if not isinstance(intent, dict) or set(intent) != {"intent", "item_id", "bag_id"}:
                raise ValueError("Intent declarations cannot embed completion labels or poses")
            item, bag = intent["item_id"], intent["bag_id"]
            if intent["intent"] != "PACK_ITEM" or item not in item_bag or item_bag[item] != bag:
                raise ValueError("PACK_ITEM must target the item's correct bag")
            if item in seen:
                raise ValueError("Each item is intended exactly once")
            seen.add(item)
            actual_bags.append(bag)
            actual_items.append(item)
        if seen != set(item_bag):
            raise ValueError("Each policy must cover exactly the twelve items")
        if actual_bags != [bag for bag in order for _ in range(3)]:
            raise ValueError("Intents must follow the declared contiguous bag order")
        sequence = tuple(actual_items)
        if sequence in sequences:
            raise ValueError("Full pack sequences must be distinct")
        sequences.add(sequence)
        for bag in BAG_MEMBERSHIP:
            within_orders[bag].add(tuple(i["item_id"] for i in intents if i["bag_id"] == bag))
    if any(len(orders) < 2 for orders in within_orders.values()):
        raise ValueError("Examples must also vary order within every bag")
    return {"status": "DECLARATION_VALIDATED_RUNTIME_PENDING", "policies": 8,
            "intents_per_policy": 12, "executed_actions_claimed": 0}


def assert_public_variation_free(payload, declaration):
    """Reject private-plan keys/IDs in candidate public JSON, including captions.

    This is a guard for callers, not an implemented model-input pipeline.  Public
    object names, factual state and the complete static action menu remain legal.
    """
    validate_variations(declaration)
    private_ids = {policy["variant_id"] for policy in declaration["policies"]}

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in PRIVATE_INPUT_KEYS or key in private_ids:
                    raise ValueError("Private human variation field leaked to public input")
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
        elif isinstance(value, str) and any(private_id in value for private_id in private_ids):
            raise ValueError("Private variant ID leaked to public input/caption")

    visit(payload)

