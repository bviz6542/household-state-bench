# Family travel: living-room packing v3

This new authored task reuses the four original bags, twelve original items and
their existing source/license records. Both the person and Spot bring bags and
items from the rooms to the **living-room coffee table, table_10**. Only the
person packs. Either partner can carry a finished bag to the entrance.

The task ends when the exact twelve item-to-bag memberships are committed, all
four finished bags are currently released and supported at the entrance, both
hands are empty, and no work/input slot, claim or job remains occupied.

| Bag | Required contents | Initial bag surface |
| --- | --- | --- |
| 배낭 / backpack | reading_book, crayons, handheld_game | bedroom_1 table_22 |
| 캐리어 / suitcase | hat, hand_towel, sneaker | bedroom_2 table_13 |
| 음식 가방 / lunch_cooler | snack_cup, chocolate_bar, raisin_chocolate | kitchen_1 counter_19 |
| 세면 가방 / toiletry_bag | conditioner_tube, boxed_cleanser, boxed_moisturizer | bathroom_1 table_37 |

The twelve item source groups and offsets remain those observed in the old
run08. In particular, the backpack contents still begin on counter_53; moving
the backpack itself to bedroom table_22 does not silently move its contents.
The new bag poses are single CPU-authored candidates with native checks pending.

## Work flow and choices

There is one bag work slot and two item input slots. A partner claims an
available bag and the exclusive work slot, then actually picks, carries and
releases the same bag there. Either partner can supply an item to an available
input slot or return an unpacked input to its original source. No selected
private human priority is provided to Spot as an answer.

For packing, the person selects any correct item that has actually arrived and
been released. The person claims and grasps its exact native ID, reaches one
final seated pose with the item near the active bag, then holds that static pose
for **30 measured native seconds**. Hand/held-item residuals and ownership must
remain valid during the interval. This is deliberately stationary packing;
there is no repeated reaching animation during those thirty seconds. Actual
release near the bag and a correct membership commit are required afterwards.
Only then may the same item be hidden. A timer or disappearance alone does not
complete packing.

After three items, the person finishes the bag for **two native seconds in
place**. The finished bag stays released on the same coffee table. There is no
completed-bag side table or hidden swap. Either actor may deliver it. The
conservative bag-slot reservation remains held until that same bag's entrance
release, support, contents and empty-hand acknowledgement. Pickup or intent
alone cannot admit the next bag.

The human may self-supply a missing bag or item, return a blocking input, and
deliver a finished bag. Private policies change bag preference and current-action
priority: `private_priority_01` prefers packing after finish/delivery, `_02` may
supply another admissible item before packing, and `_03` prefers returning an
unneeded input. Availability, capacity and claims determine admissible choices.
Several robot actions may help at a given moment; a unique fixed complementary
action sequence is not GT.

## Static action language and observations

The robot sees the full **33-action** language: `SUPPLY_BAG` for each of four
bags, `SUPPLY_ITEM` and `RETURN_ITEM` for each of twelve items,
`DELIVER_READY_BAG` for each of four bags, and `WAIT`. A tool may reject an unmet
current precondition and must preserve the real feedback. Packing and finishing
are human-only work, not robot actions.

The model receives three same-tick images in bird/human/robot order, the public
mission and requirements, the complete static grammar, and its last eight
actual tool-feedback records. Identity labels use current native projections.
Private policy IDs, future human order or timing, helpful-action GT, readiness
or remaining-progress oracles and evaluator labels stay out of model inputs.
Viewer progress overlays are separate from saved model-input images.

## Layout evidence and remaining checks

The old run08 recorded table_10 at `[-2.880988359, .171179667, -2.062209845]`
with a ray-measured top near `.354908228m`. Positions near `x=-3.23` were bag
origins on that table. The old work surface at approximately `[-6.81, .381,
-7.67]` was **dining table_32** and is not the new packing surface. The old
[run08 report](evidence/family_reference_run08.json) is geometry/provenance
context, not validation of this workflow.

The one proposed chair uses the unchanged `packing_chair` asset on the east
side, facing the coffee table. Its original visual seat anchor is reused.
Its authored height uses a nearby same-house rug observation; floor/support at
the new chair point, seat/foot/hand fit and entry/exit motion remain unmeasured.
The bag slot is on the right of table_10 and the two inputs on its left, allowing
the old flat suitcase work orientation without overlapping the two input AABBs
in the CPU layout calculation. Native geometry, clearance and reach still govern.

`definition.json`, `layout.json`, `private/human_policies.json` and
`checklist.json` have passed 24 combined CPU contracts. Native checks remain pending. There has been no native run or
model call for v3. A complete uncut scripted reference, actual acknowledgements
and current-state audit are required before readiness or efficiency claims.
Subsequent model execution uses the unmodified pretrained Qwen27B; this work
does not authorize SFT, RL, LoRA or other weight training. Rigid-bag membership
and stationary human work are semantic abstractions, not cloth, zipper,
bag-interior or force-contact simulation.
