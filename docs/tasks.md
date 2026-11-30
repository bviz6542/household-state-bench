# Five refined household tasks

These are current final arrangements. The listed grouping is not a required
execution sequence or actor assignment. Each case has ten ordinary objects,
two real open bins, and fifteen final predicates. The logical initial supports
are declared in the definitions; world poses and reachability remain to be
authored and validated.

| Case | Theme | Final arrangement |
| --- | --- | --- |
| 9501 | Family travel preparation · 가족 여행 준비 | Activity kit in bin 1 to `bench_51`; personal-care kit in bin 2 to `table_30`; four distinct closed bags on `table_32`. |
| 9502 | Two-person dinner setup · 두 사람 저녁상 | Prepared casserole, bread, two plates and two spoons on `table_32`; serving kit in bin 1 to `table_30`; cleanup kit in bin 2 to `bench_48`. |
| 9503 | Guest-stay preparation · 손님 숙박 준비 | Wash and skincare kits in separate bins; wash-area and bedside supplies placed; unused figurines stored away. |
| 9504 | Drawing setup and return · 그림 활동 준비와 정리 | Drawing kit in bin 1 to `table_32`, panda on `table_46`; unused play kit in bin 2 to `chest_of_drawers_61`; other loose supplies restored. |
| 9505 | Workspace relocation · 재택 작업 공간 이전 | Actual closed laptop, monitor, keyboard, mouse and dock on existing full-height `table_32`; spare equipment in bin 1 to `table_30`; play kit in bin 2 to `chest_of_drawers_61`. |

## 9501: travel

- Bin 1 exact contents: `notebooks`, `crayons`, `game`.
- Bin 2 exact contents: `conditioner_tube`, `boxed_cleanser`, `boxed_moisturizer`.
- Loose bags: `backpack`, `suitcase`, `lunch_cooler`, `toiletry_bag`.

The JanSport backpack, rolling suitcase, lunch cooler and toiletry pouch are
visually distinct ordinary movable objects. Their closed meshes are not
PACK targets. The activity and care products go into actual open bins, with
no disappearing objects or logical bag-membership shortcut.

## 9502: dinner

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

- Loose equipment: `laptop`, `monitor`, `keyboard`, `mouse`, `dock`.
- Bin 1 exact contents: `drive`, `ink`, `cable`.
- Bin 2 exact contents: `game`, `crayons`.

`drive` and `ink` remain the actual sealed spare-equipment boxes. The main
devices use acquired device meshes rather than stand placeholders. The
destination is the source house's existing full-height table, not the two
new desks from a separate scripted prototype. Closing/opening the laptop,
electrical installation and typing are outside this task contract.

## What a rollout will decide

At each boundary, the robot observes the current images and factual state and
chooses one public action. It can place a loose item, pack an item, move a bin,
wait for the other partner, or finish. The human independently follows its
private priorities. Goal progress can change after either partner acts. A
future validated reference must demonstrate this exact new physical setup
before model rollouts are reported; the above examples are definitions, not
newly observed trajectories.
