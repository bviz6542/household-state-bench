"""CPU-only static protocol builder. No simulator, inference, seed or model startup."""
import json
from pathlib import Path
import sys


def build_protocol():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from household_state_bench.family_workflow import BAG_MEMBERS
    from household_state_bench.family_livingroom_config import (
        PACK_SECONDS, PACK_VISIBLE_HOLD_SECONDS, PACK_LOWER_SECONDS, FINISH_SECONDS,
        TRANSPORT_PUTDOWN_SECONDS, timing_config)
    objects = [key for bag, members in BAG_MEMBERS.items() for key in (bag, *members)]
    items = [key for key in objects if key not in BAG_MEMBERS]
    grammar = (['SUPPLY_BAG '+key for key in BAG_MEMBERS]
        + ['SUPPLY_ITEM '+key for key in items]
        + ['RETURN_ITEM '+key for key in items]
        + ['DELIVER_READY_BAG '+key for key in BAG_MEMBERS] + ['WAIT'])
    prompt = f'''You control Spot in a family-trip collaboration task. Observe three images from the same paused state, ordered bird, human, robot. Current identity labels ground object names; they do not indicate readiness or a recommended action.

PUBLIC GOAL
Collect the scattered bags and items at the living-room coffee table, NOT the dining table. Only the person can pack the twelve items into their four assigned bags. Finally put all four completed bags at the entrance, with both actors empty handed and no pending work.

PUBLIC MECHANICS
Both Spot and the person may carry bags from their rooms to the coffee table, supply ordinary items, return unpacked items to their sources, and carry completed bags from this SAME coffee table to the entrance. The person does not have to stay seated or keep packing: they may stand up to supply or deliver instead. Their private priority and future choices are not supplied.
The coffee table has one bag work slot, one bag waiting slot and two shared item slots. While one bag is being packed, either partner may bring another bag or items assigned to another bag if there is free space. A bag must be in the work slot before the person can pack it. Moving a waiting bag into the free work slot requires an actual pick, carry and release; it never switches places automatically. Slot reservations follow actual physical vacancy, and an object's ownership claim remains active until its action is acknowledged. Do not take an object held or reserved by the other actor. Do not move a bag during human packing or finishing.
Only the person packs. While seated they look toward the bag, brace its rim with one hand and loosely curl the other hand around an item held visibly in the air above it. Each item takes about {PACK_SECONDS:g} native seconds in total: {PACK_VISIBLE_HOLD_SECONDS:g} seconds of visible held pose followed by {PACK_LOWER_SECONDS:g} seconds of controlled lowering, then release and explicit commit. Merely supplying an item, waiting, or hiding it is not packing. When placing an item on the coffee table the person first faces it, bends and lowers the held item over {TRANSPORT_PUTDOWN_SECONDS:g} seconds, releases it, and retracts before turning to leave. Robot put-down uses a separate {TRANSPORT_PUTDOWN_SECONDS:g}-second kinematic lowering. Finishing requires a further {FINISH_SECONDS:g} native seconds; a finished bag remains on the coffee table until either actor transports it. The rigid bags use explicit semantic membership, NOT simulated interiors or cloth. No separate ready table is used.
SUPPLY_BAG brings and releases a named source bag in the work slot if free, otherwise the waiting slot if free. For an already waiting bag, the same command explicitly carries it into the free work slot. SUPPLY_ITEM brings and releases any named ordinary item into a free shared item slot, including items assigned to other bags. RETURN_ITEM returns a released unpacked item from the coffee table to its declared source. DELIVER_READY_BAG carries a finalized, released work-slot bag to the entrance; the work slot becomes available after that bag has physically cleared it. WAIT advances 1 native second while the person can continue working. A valid command may fail its current preconditions; read your actual feedback.

BAG ASSIGNMENTS
''' + '\n'.join(bag+': '+', '.join(members) for bag, members in BAG_MEMBERS.items()) + '''

Choose exactly one complete action line from the static grammar. Multiple actions may help. Use only the public mission, current images and your actual previous feedback. Do not assume future human order or output an explanation.'''
    protocol = dict(schema='family_livingroom_inference_v4_staging', scenario_id='family_travel_livingroom_v3',
        status='CPU_PROTOCOL_ONLY_NOT_MODEL_EVALUATED', model='Qwen/Qwen3.8-27B',
        revision='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0', object_ids=objects,
        bag_assignments=[dict(id=bag, required_item_ids=list(items)) for bag, items in BAG_MEMBERS.items()],
        complete_static_grammar=grammar, neutral_prompt=prompt, image_order=['bird','human','robot'],
        public_region_ids=['livingroom_table','entrance'],
        staging_contract=dict(bag_work_slots=1,bag_waiting_slots=1,shared_item_slots=2,
            other_bag_prefetch_permitted=True,waiting_bag_promotion='EXPLICIT_SUPPLY_BAG_TRANSPORT',
            slot_vacancy_authority='ACTUAL_NATIVE_CLEARANCE_ACK',static_action_mask=False),
        pack_seconds=PACK_SECONDS, finish_seconds=FINISH_SECONDS, wait_seconds=1.0,
        pack_visible_hold_seconds=PACK_VISIBLE_HOLD_SECONDS, pack_lower_seconds=PACK_LOWER_SECONDS,
        transport_putdown_seconds=TRANSPORT_PUTDOWN_SECONDS, timing_profile=timing_config(),
        private_human_future_exposed=False, training=False, optimizer_steps=0)
    return protocol


def main():
    root = Path(__file__).resolve().parents[1]
    protocol = build_protocol()
    target = root/'benchmark/scenarios/family_travel_livingroom_v3/inference_protocol.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError('Preserve an existing protocol; this CPU builder is one-shot')
    target.write_text(json.dumps(protocol, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
