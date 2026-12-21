# Evening personal-care routine V2 — source checkpoint

This is the user's expanded routine: basin cleansing, shampoo/hair rinse,
brushing and towel drying; vanity lotion and hair drying; pajamas and bed rest.
It excludes a shower or body-washing task. The checkpoint contains source,
small original asset payloads and recipes, motion adapters and candidate placement
definitions. It is
**CPU_CONTRACT_TESTED**, with **native_ready: false**. No V2 complete reference,
uncut reference video or Qwen27B episode has run.

## Goal and choices

The person finishes eight acknowledged works: `WashFace`, `ShampooHair`,
`BrushTeeth`, `TowelDry`, `Moisturize`, `BlowDryHair`, `ChangeClothes`, `Sleep`.
The first three may use different private priorities; all precede towel drying.
Both vanity works precede changing, then bed rest. A small private policy may
choose another currently feasible work, fetch missing props or clear the used
towel. Its selected ID and future plan are not model input.

Both actors may carry released, unclaimed tools. Robot actions are the static
19-command catalog: `SUPPLY_ITEM` and `RETURN_ITEM` for nine IDs, plus `WAIT`.
The robot cannot perform personal care or clothing changes. A supply-first
robot and human towel return are one reference preference, not a unique correct
allocation. Another useful action is not scored wrong just because it differs.
The person is not forced to idle so that the robot appears helpful.

Completion requires all eight work acknowledgements, current required supports,
verified declared worn representation and bed-rest pose, empty hands and no
remaining work, transport, claims or space leases. Timers alone cannot complete
work. Used towels cannot become clean through a return action.

## Nine tools and meaningful transport

All positions below are authored candidates, not validated V2 placements.
The exact poses and current-support requirements are in the
[layout](../benchmark/scenarios/after_work_hygiene_v2/layout_candidate.json) and
[object map](../benchmark/scenarios/after_work_hygiene_v2/object_locations.json).

| Tool | Initial / work location | Final location |
| --- | --- | --- |
| Toothbrush | Basin brush rest | Same brush rest |
| Toothpaste | Basin oral-care place | Same place |
| Rinse cup | Basin cup place | Same place |
| Cleanser | Basin cleanser place | Same place |
| Shampoo | Basin shampoo place | Same place |
| Clean towel | Bedroom linen shelf → basin towel place | Laundry hamper interior after face/hair use |
| Lotion | Bedroom vanity | Same vanity place |
| Hairdryer | Bedroom vanity | Same vanity place |
| Folded pajamas | Linen/clothes shelf → changing bench | Explicit worn visual representation after real human use/release |

Resident tools are grasped, used and released in place; arbitrary moves between
adjacent basin positions are not mandatory chores. Useful robot help is bringing
the towel from storage while the person is busy, preparing pajamas when that
avoids a detour, and recovering a released used towel. Whether this actually
saves effort or time remains unmeasured.

The scene candidate reuses house `102817140` and its basin counter, bed and
changing bench. It adds a 0.90 × 0.45 × 0.78 m vanity, a two-level linen shelf and
an open laundry hamper. The old low `table_22` is retained as original furniture,
not mislabeled a standing vanity. Bed center-of-mass is never treated as the
mattress surface; an actual bed geometry/image review is required before lying.

## Assets and motions included

The [inventory](../assets/after_work_hygiene_v2.json) records sources, licenses,
metric dimensions, hashes and marker/config recipes. Thirteen new original
procedural meshes cover shampoo, dryer, folded pajamas, seven rigid worn visual
parts, shelf, hamper and vanity. They are CPU-built authoring assets; successful
native import, fit, visibility and support are pending. Existing original
rinse-cup distribution rights remain unresolved: its external server binding is
preserved, and this checkpoint neither redistributes nor relicenses that cup.
The thirteen small original CC0 meshes, native configs, source markers, CPU
previews, license and producer snapshot are included under
`assets/payloads/after_work_hygiene_v2/`: 54 files, 498,195 bytes copied from the
existing generated payloads without regeneration. Inventory paths resolve from
a clean clone for these originals. CPU previews are triangle renders, not Habitat
scene images. Large datasets, upstream assets and videos remain external; the
external rinse cup is not included.

The [motion contract](../benchmark/scenarios/after_work_hygiene_v2/motion_bindings.json)
implements 15 phases: bent face/scalp washing and rinsing, dispensing/brushing,
standing towel/lotion/dryer work, changing and bed entry/rest. Actual movement,
same-object grasp/release and current support must produce the work evidence.
Seven rigid pajama pieces require measured native bone alignment plus same-pose
raw before/after RGB and actual object-ID visibility evidence. Bed rest requires
actual mattress geometry and current body/support readbacks. No timer-only
clothing or sleep fallback is allowed. These adapters are source implemented;
none of these V2 motions has been executed in Habitat.

This is authored kinematic household work, not fluid/skin/oral-contact physics,
cloth simulation, electrical/thermal validation, biological washing efficacy or
physiological sleep. Draft phase sample counts are not measured human durations
or a frozen execution plan.

## What actually ran

| Static prerequisite attempt | Actual scope and outcome |
| --- | --- |
| Seed `107040000` | One Env initialization, then root bounds-read failure before per-object raw logging. Exact furniture/cause cannot be established. Env and owned worker closed. |
| Seed `107040001` | One Env initialization. `table_22` / native ID 46 had finite positive cached/computed/readback bounds, but the reader required an `is_empty` property absent from installed `_magnum.Range3D`. Env and owned worker closed. |

Both attempts stopped **before new fixture/tool authoring, images, transport,
care or model calls**. The second is a range-reader API incompatibility, not
proof that a prop cannot fit. It does not establish the first attempt's cause.
Both consumed seeds and raw failures are preserved and must not be replayed.
The current V2-only range helper accepts measured finite ordered positive
min/max without assuming that unavailable API. That is a source fix; actual
Native3.9 class and full scene validation have not been attempted after the fix.
Its independent source review plus five narrow CPU cases pass; the downstream
provisional initializer explicitly tolerates missing `is_empty` with finite
min/max. No deterministic initializer blocker was found by this source review,
which still does not establish actual native readiness. Shared historical
range code remains unchanged. Native execution is paused for this publication.

A combined post-integration CPU receipt records 96 passing contract tests,
zero skipped tests and no SDK/model imports. It predates the latest narrow range
helper revision. Source review and CPU tests do not establish native layout,
rendered motion, complete video or VLM performance. Current records are linked
from the [checkpoint manifest](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/benchmark/evidence/hygiene_evening_v2_authoring_v1/manifest.json)
and [checklist](../benchmark/scenarios/after_work_hygiene_v2/checklist.json).

## Inputs and remaining validation

The intended public interface keeps three same-tick images (`bird`, `human`,
`robot`), a static goal/action grammar and actual own feedback. Future human
order, private policy, GT, evaluator progress and viewer overlays stay excluded.
Actual V2 camera examples/readability have not been captured. The full native
entry, scene adapter, garment QA, spatial access and reference driver are included
in this source checkpoint. Their presence does not authorize a readiness flag.

Remaining gates are actual fixture/tool support and access, reviewed bed and
camera geometry, garment fit/visibility, all eight native works plus final
cleanup, a complete uncut video and actual current terminal/exit audit. Only
then can a separately frozen Qwen27B pilot proceed. No SFT, RL, LoRA, learned
head or 8B run is part of this work.

Earlier [H22 complete reference](personal_hygiene_completion.md) and
[V24 Qwen episode](personal_hygiene_access_v24.md) remain preserved **older
scenario** evidence. Their video or success is not reused as a V2 result.
