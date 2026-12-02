# Household task definitions

## Three additional workflow implementations

| Scenario | Household outcome | Actual readiness |
| --- | --- | --- |
| [Home exercise](home_exercise.md) | Human deadlifts the retained2.2mbarbell, then stretches/wipes; partners prepare and clear released props. | CPU source reviewed. First native origin import stopped at a frame-calibration guard; layout/work/video pending. |
| [After-work personal care](after_work_hygiene.md) | Human brushes teeth, washes/dries face and moisturizes; robot supplies and returns tools. | CPU component source reviewed; tool-frame binding and full native workflow/video pending. |
| [Workspace relocation](workspace_relocation.md) | Free the shared table, move devices, prepare/work at the dedicated desk and physically clear the cable. | Complete primary reference/video; one27B protocol pilot incomplete at conservative budget admission (1 robot MOVE succeeded); earlier2 runtime interruptions unscored. |

Definitions live under the corresponding versioned scenario IDs. Their task-owned
reference scripts have fresh-seed and GPU-owner gates. The historical final-state
cases remain available separately; a source implementation is not a successful
Habitat run. Source reviews and the preserved first diagnostic are in
[`docs/evidence/three_task_source_v1`](evidence/three_task_source_v1/manifest.json).


**Current 9501 is the [four-bag family packing workflow](family_travel_packing.md).**
Its authoritative version is `benchmark/scenarios/family_travel_packing_v2/definition.json`.
9502–9505 keep the historical descriptions below pending the same goal/resource review.
The historical two-bin 9501 remains available only through explicit `--legacy` inspection/build.

The retained final-state cases below have the historical arrangements. Their grouping is not a required
execution sequence or actor assignment. Retained 9502–9505 and historical 9501 each have ten ordinary objects,
two real open bins, and fifteen final predicates; current 9501 has four bags and twelve contents. The logical initial supports
are declared in the definitions; world poses and reachability remain to be
authored and validated.

| Case | Theme | Final arrangement |
| --- | --- | --- |
| 9501 | Family travel preparation · 가족 여행 준비 | Four bags, each with its three specified items packed by the human; all completed bags released at the entrance. See current workflow definition. |
| 9502 | Two-person dinner setup · 두 사람 저녁상 | Prepared casserole, bread, two plates and two spoons on `table_32`; serving kit in bin 1 to `table_30`; cleanup kit in bin 2 to `bench_48`. |
| 9503 | Guest-stay preparation · 손님 숙박 준비 | Wash and skincare kits in separate bins; wash-area and bedside supplies placed; unused figurines stored away. |
| 9504 | Drawing setup and return · 그림 활동 준비와 정리 | Drawing kit in bin 1 to `table_32`, panda on `table_46`; unused play kit in bin 2 to `chest_of_drawers_61`; other loose supplies restored. |
| 9505 | Workspace relocation · 재택 작업 공간 이전 | Actual closed laptop, monitor, keyboard, mouse and dock on existing full-height `table_32`; spare equipment in bin 1 to `table_30`; play kit in bin 2 to `chest_of_drawers_61`. |

## 9501: travel

- Backpack: reading book, crayons, handheld game.
- Suitcase: hat, hand towel, one sneaker.
- Food bag: snack cup, chocolate bar, raisin chocolate.
- Toiletry bag: conditioner, boxed cleanser, boxed moisturizer.

Human packing happens at the living-room work table; robots assist with supply
and ready-bag delivery. Supply precedes packing and complete packing precedes
delivery, while three private bag priorities can vary. Within the active bag,
the human chooses an appropriate already released item rather than waiting for
a hidden fixed next item. The primary scripted native reference passed independent
decoded audit. The [actual image-based model pilot](family_qwen_pilot_v4_results.md)
and separate [privileged state diagnostic](family_native_state_diagnostic_v2_results.md)
each completed 192 calls and 0/3 tasks. Other policy/position variants remain
unvalidated; these small pilots are not general benchmark results or training.
[Full goals, resource states and private-policy boundary](family_travel_packing.md).
New tasks follow the [shared authoring rules](task_authoring_rules.md).

## 9502: dinner

The list below is the preserved historical final-state case. The separate
[dinner v4 preparation workflow](dinner_preparation.md) includes washing,
chopping, cooking and same-pot serving, with one primary-policy scripted
reference independently audited. Four generative-Qwen episodes and two learned-
head episodes have now completed (256 generated-action decisions and 72 head
queries). A small frozen-backbone head trained for 100 updates on sixteen
native teacher samples. See the [actual outcomes and limitations](dinner_frozen_head_pilot_v1_results.md);
this is supervised imitation, not RL or a general benchmark success rate.

- Loose dining items: `casserole`, `plate_1`, `plate_2`, `spoon_1`, `spoon_2`, `bread`.
- Bin 1 exact contents: `bowl`, `mill`.
- Bin 2 exact contents: `soap`, `sponges`.

This task arranges a prepared meal and related supplies. It does not simulate
washing, chopping, heating or eating. The casserole keeps the original asset
identity; it is not relabeled as a procedural cooking pot.

## 9503: guest stay

- Bin 1 exact contents: `soap`, `rinse`; destination `bench_48`.
- Bin 2 exact contents: `cream`, `serum`; destination `table_22`.
- Loose goals: `basket` to `table_37`, `sponges` to `counter_19`, `glass` and
  `notebooks` to `table_13`, `panda` to `stand_55`, `orange` to `chest_of_drawers_61`.

The compact blue-bin source profile is retained for this case. Rinse means
the actual wash-area mug asset, not a newly invented liquid interaction.

## 9504: drawing

- Bin 1 exact contents: `book`, `crayons`, `notebooks`.
- Bin 2 exact contents: `orange`, `game`.
- Loose goals: `panda` to `table_46`, `frame` to `shelves_26`, `tray` to `table_10`,
  `sponges` to `bench_48`, `ink` to `stand_55`.

The original children's activity book is retained, not replaced by the general
reading book from a separate travel asset pack. Drawing itself is not an
extra action or completion condition.

## 9505: workspace

Current authored workflow: [workspace relocation v2](workspace_reference_v15.md). The older final-state contract below is retained as historical source, and does not replace the new prepare/setup/use/cleanup goal.

- Loose equipment: `laptop`, `monitor`, `keyboard`, `mouse`, `dock`.
- Bin 1 exact contents: `drive`, `ink`, `cable`.
- Bin 2 exact contents: `game`, `crayons`.

`drive` and `ink` remain the actual sealed spare-equipment boxes. The main
devices use acquired device meshes rather than stand placeholders. The
destination is the source house's existing full-height table, not the two
new desks from a separate scripted prototype. Closing/opening the laptop,
electrical installation and typing are outside this task contract.

## What a rollout will decide

This section describes only the retained historical final-state runtime. The
corrected family workflow uses its separate native dispatcher and pilot reports.

At each boundary, the robot observes the current images and factual state and
chooses one public action. It can place a loose item, pack an item, move a bin,
wait for the other partner, or finish. The human independently follows its
private priorities. Goal progress can change after either partner acts. A
future validated reference must demonstrate this exact new physical setup
before model rollouts are reported; the above examples are definitions, not
newly observed trajectories.
