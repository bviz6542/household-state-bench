# Family travel: living-room packing v3

**One complete, uncut scripted native reference is verified for private_priority_05, seed106040013 (R19).** All twelve required item memberships were committed, all four bags were finished and currently supported at the entrance without overlap, both actors were empty handed, and no slot or job remained pending. The owned environment closed and its PID exited. The recording contains3,185 frames at10fps; final native time was318.4seconds /3,184 control ticks. See the [independent current-terminal/owned-close note](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/independent_actual_reference19_consistency_v1.json) and [exact evidence manifest](../benchmark/evidence/family_livingroom_v3/revision19_source/copy_manifest_v1.json).

This establishes one feasible authored division, not a unique or optimal GT. Global `native_ready` remains **false**: the observed human waiting-pickup and source-to-work body-plan failures are preserved, and all33 actions/other human branches were not validated. Model calls were zero; this is not a Qwen27B performance or comparative-efficiency result. No frozen source, task definition, checklist, layout, public input or readiness flag was changed by this documentation update.

| Video cue (frame /10fps) | Reviewed behavior |
| --- | --- |
| 00:31.8 /00:32.3 /00:32.8 | Human faces the coffee table, bends/lower while holding the suitcase, then retracts the empty hand after release. |
| Around00:49 and00:54 | Examples of the visible held-item AIR pose during five-second packing, followed by controlled lowering. |
| 02:13.1 | Toiletry bag staged before the suitcase finishes. |
| 03:34.4 | Lunch cooler staged before the toiletry bag finishes. |
| 05:18.4 | Final current view: four bags at the entrance and both actors empty handed. |

These cues use ROOT's [reviewed frame indices](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/ROOT_selected_frames.json) and [RGB review](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/ROOT_RGB_review_v1.json). ACK boundaries may require the neighboring frame; video positions do not replace the measured native event clock. Individual small fingers are not resolved in every composed image. The mild15-joint curl is supported by612 saved current-pose readback rows across12 Pack commits; initial measurements are included, so these are not612 motion intervals.

The person completed all twelve five-second Pack operations and four two-second Finish operations, then delivered the backpack, suitcase and toiletry bag. The robot performed the three actual waiting-to-work promotions and delivered the lunch cooler. Both supplied items. There were seven completed human held-table placement helpers. The [final native audit](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/terminal_native_audit.json) preserves exact membership, live16-ID, current support, non-overlap and native-hand checks.

Metrics retain their original predicates: strict dispatch-bound prefetch count0, separately named current-at-release-before-later-Finish relation3, and completed other-bag item release inside a literal five-second Pack window0. The movie demonstrates early physical staging before Finish under the separate current-release relation. No metric was rebound to produce a more favorable count or interpreted as causal time savings.

Raw [result.json](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/reference19_result.json) remains `CURRENT_TERMINAL_PENDING_OWNED_CLOSE`, exactly as written before outer cleanup. Finaltick3184, the native audit, [owned cleanup](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/owned_cleanup.json) and [owned exit](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/owned_exit_reference19_v1.json) together establish the closed successful case. The older [progress snapshot at tick3180](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/stale_progress_raw_tick3180.json) is preserved. The [PC/video receipt](../benchmark/evidence/family_livingroom_v3/revision19_source/reference19_closed/reference19_PC_verification_v1.json) links323 files and the uncut video hash; transport verification alone is not task success.

| Preserved development history | Observed outcome |
| --- | --- |
| Full R11-R16 | Runtime ERROR attempts retained; full R16 completed one backpack before a low-toiletry body-cap stop. |
| R17 one-pose prerequisite | Actual low-toiletry fixture PASS, reused only at unchanged function scope. |
| Full R17, private01 | ERROR at tick2592 /259.2 native seconds:9 Pack commits and3 finished/delivered bags. Human lunch waiting-pickup failed before grasp. |
| Full R18, private04 | ERROR at tick2128 /212.8 native seconds:6 Pack commits and2 finished/delivered bags. Human lunch source-to-work root plan0.562142m exceeded the unchanged0.45m cap before7D fitting. |
| Full R19, private05 | Current-terminal and owned-close PASS for this one case:12 Pack,4 Finish,4 delivered bags. |

Private05 was selected **after the preserved private01 and private04 development failures**. It retains04's uniform preference for the robot to promote waiting bags. It additionally leaves a fresh room-source bag out of the human automatic work-slot choice while the current waiting slot has an occupant or reservation. Source-to-waiting supply and source-to-work supply with no queue remain selectable. Human enabled actions/direct claims and other item/packing/finishing/delivery help are unchanged; another currently preferred help precedes WAIT. There are no per-bag exceptions or failure-triggered fallbacks. This is a new reference condition, not a physical repair or matched causal comparison.

The native entry/controller/held helper/shared route, table/chairs/assets/poses, timings, public33-action grammar and three-image input remain unchanged from R17. Only task-local private selection and its canonical/packaged catalog add05; original01-04 and legacy globals remain intact. The selected policy and future choices stay outside model input. [Source author](../benchmark/evidence/family_livingroom_v3/revision19_source/private_promotion_policy_author_readiness_v19.json), [independent source peer](../benchmark/evidence/family_livingroom_v3/revision19_source/private_promotion_policy_source_peer_v19.json), [ROOT scope](../benchmark/evidence/family_livingroom_v3/revision19_source/private_promotion_policy_root_review_v19.json) and [operator review](../benchmark/evidence/family_livingroom_v3/revision19_source/root_operator_review_v19.json) remain separate from the new actual-case evidence. ROOT's107-test family check was a CPU software check and was not repeated here.

Membership and packing remain semantic, with rigid bags and kinematic attachments. Skeleton/facial proxies and surface checks do not establish cloth interiors, force/contact, physical footplant, balance, collision-free skin or optical gaze. Earlier R8 completion, [R18 closed failure](../benchmark/evidence/family_livingroom_v3/revision19_source/closed_reference18/actual_reference18_consistency_v1.json) and every other preserved attempt remain scoped history.

## Historical staged preparation and human table placement design (R9)

The R9 design adds a same-table waiting-bag area alongside the work bag
and two shared item inputs. Either partner may prefetch a different bag or its
items before the current bag is finished. SUPPLY_BAG also performs an explicit
pick/carry/release from the waiting area into an empty work area. Native origin
clearance frees physical capacity while retaining the object lease; late ACKs
must preserve a newer occupant. The scripted robot uses current released inputs
to start next-bag transport early, without reading the human private priority.

Human table placement now faces the actual table direction, lowers the still-held
object while bending, releases after actual endpoint/support checks, and retracts
empty before another task may turn/depart. Nominal phases are0.4/0.6/0.4seconds.
The left packing hand has an authored mild15-joint curl. Camera direction uses
current native hip/neck geometry rather than a scalar root-angle approximation.
R11 supplies component evidence for the layout and packing poses. The R19 full
reference above supplies fresh current-case evidence for private05; it does not
validate every other human transport branch. R8 remains immutable prior evidence.

## Historical five-second profile — R8 reference validated

The user requested bag-directed head pose, a right-hand bag-bracing gesture,
and a clearly visible item held in the left hand above the bag. R7 uses one
bag-specific AIR pose, then lowers only the left arm. The nominal item packing
interval is **5 seconds total: 4.2 seconds in AIR plus 0.8 seconds lowering**.
Native clock quantization may slightly exceed those thresholds and is recorded.
General transport placement lasts 0.6 seconds; its released rigid-object motion
is an explicit kinematic depiction, not contact or hand-tracking evidence.
FinishBag remains 2 seconds. Goals, assets, room placements and action options
remain unchanged. The gaze measurement uses an authored URDF facial-forward
proxy and actual head FK; it is not optical eye-tracking evidence.

R8 passed the twelve-fixture native visual prerequisite, followed by one complete
scripted reference: twelve five-second packings, four two-second finishes and
four bags currently at the entrance, with empty hands/slots and no pending job.
The owned environment closed. It recorded 318 native seconds /3180 ticks and
3181 uncut10fps frames; first visible packing is at video33.2 seconds. See the
[historical R8 completion evidence](../benchmark/evidence/family_livingroom_v3/reference08/completion_link_v1.json).

The first visual probe stopped after9/12 because the fixed-torso right-hand fit
missed the toiletry-bag rim. Its failed raw is preserved. R8 adds one bounded
common-torso/bilateral refinement for every new seated AIR fit, before head aim,
with the same hand targets, seat, legs, root and tolerances. All12 visual fixtures
then passed. These two prerequisites are separate from the one complete reference.
The earlier R6 recording below uses the older30-second profile and remains
historical evidence; model and other-policy results are still unexecuted.

Historical R6 validation: **one complete scripted native reference** for
`private_priority_01`, fresh seed`106010005`, source profileR6. All twelve item
memberships and four finished bags at the entrance passed the final current-state
checks; hands and pending jobs were empty, and the owned environment closed.
Native duration560.096 seconds,5601 control ticks,5602 uncut video frames at10fps.
This is a feasibility reference, not a unique optimal solution or a Qwen result.
The other two private policies and the new-version Qwen27B evaluation remain
unexecuted. See the [scoped evidence](../benchmark/evidence/family_livingroom_v3/reference06/independent_actual_reference06_consistency_v1.json)
and [PC/video integrity receipt](../benchmark/evidence/family_livingroom_v3/reference06/actual_PC_verification_v1.json).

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
The bag poses were declared once. All sixteen bag/item source-support checks passed, and the R6 primary-policy case completed the full workflow. This does not validate every legal transport choice or private-policy variation.

## Work flow and choices

There is one bag work slot, one waiting-bag slot and two shared item input slots. A partner claims an
available bag and the exclusive work slot, then actually picks, carries and
releases the same bag there. Either partner can supply an item to an available
input slot or return an unpacked input to its original source. No selected
private human priority is provided to Spot as an answer.

For packing, the person selects a correct released input that is currently
available. After reaching the chair, the person attains the reviewed AIR pose.
PackStart explicitly attaches that same native item from the table to the left
hand; the displacement is logged and is not table-pick contact or standing-reach
proof. The head faces the bag, the right hand stays at a visual rim proxy, and
the left-held item is clearly above the bag. One verified cached AIR pose is
reused within a bag/seated residency; each item receives one left-arm lowering
path. Only an expected empty-hand endpoint may reset to AIR. Unexpected drift
rejects rather than triggering a corrective full-body refit.

The nominal work interval is **5 native seconds total**: a **4.2-second AIR hold**
followed by **0.8 seconds of left-arm lowering**. Body, support hand and head
remain fixed during lowering; that moving interval is never labelled whole-pose
static. Actual IDs, gaze proxy, hand residuals and ownership are checked.
Release and exact semantic membership must commit before hiding the item. A timer
or disappearance alone cannot complete work. This depicts insertion into a
rigid closed bag rather than simulating cloth or its interior.

General robot/source/floor transport retains its **0.6-second** released
kinematic depiction. Human table placement instead keeps the native item attached
to the actual hand during a body bend and lower, then releases and retracts empty.
The task claim remains held until the final same-ID/support/non-overlap ACK.
These authored paths do not establish force contact or foot planting.

The person remains seated between consecutive packing/finishing actions or waiting. A static standing restoration occurs only when the person begins a transport action; no sit/stand animation is claimed.

After three items, the person finishes the bag for **two native seconds in
place**. The finished bag stays released on the same coffee table. There is no
completed-bag side table or hidden swap. Either actor may deliver it. The work slot frees only when the held bag has actually cleared its frozen
region. The delivery claim remains held until the entrance release/support ACK.
Another actor may then physically promote a waiting bag; pickup intent alone
cannot free capacity. A late delivery ACK cannot erase the new work bag.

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
Its authored height uses a nearby same-house rug observation. Actual seated pelvis, knee, foot-bound and hand checks were recorded in the complete R6 primary-policy reference as well as the preserved earlier partial runs. This is skeleton/visual geometry rather than physical seat contact; a sit/stand transition animation is not implemented.
The bag slot is on the right of table_10 and the two inputs on its left, allowing
the old flat suitcase work orientation without overlapping the two input AABBs
in the CPU layout calculation. Native geometry, clearance and reach still govern.

The current R6 source/data pass35 combined CPU contracts and limited independent source review. One complete native reference is now preserved with actual transitions, all final current-state checks, clean owned exit and an uncut three-view video. Earlier failed attempts remain separate development evidence. No model call has been made for v3; no efficiency or model-performance improvement is established.
Subsequent model execution uses the unmodified pretrained Qwen27B; this work
does not authorize SFT, RL, LoRA or other weight training. Rigid-bag membership
and stationary human work are semantic abstractions, not cloth, zipper,
bag-interior or force-contact simulation.


## Actual engineering attempt and narrow readback successor

The first v3 reference (seed106010000) initialized one Habitat environment,
passed the initial support/non-overlap checks for all16 objects, and executed
room-to-coffee-table transport. It stopped at tick294 /29.4 native seconds before
the first packing hold began. The saved seated FK audit passed, but the compound
static-hold gate failed without saving its individual booleans. The cause of
that particular failure is undetermined; it is neither a policy failure nor
a completed packing operation. Its original295-frame/29.5-second video, raw
records and consumed seed are preserved.

The successor keeps the same layout, pose targets and30s/2s work times. It
compares actual post-application native readback against actual readback, allows
quaternion q/-q equivalence at the unchanged1e-5 tolerance, and saves every
subpredicate before rejection. It does not reapply the pose to hide drift.
27 integrated CPU contracts and a limited independent source review passed.
The new reference requires a fresh seed and a free GPU0 window; no successor
native result or VLM performance is claimed by these source checks.

See [first-attempt consistency](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/benchmark/evidence/family_livingroom_v3/actual_reference01_consistency_v1.json)
and [successor CPU evidence](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/benchmark/evidence/family_livingroom_v3/cpu_evidence_v2.json).


## Reference02 and the prospective top-envelope interaction proxy

Reference02 (seed106010001) completed the first backpack's three actual
30-second packs, two-second finish and entrance delivery. It then stopped at
tick1887 /188.696 native seconds while fitting the lunch_cooler seated pose.
The saved hand errors were .078791m and .097447m against the unchanged .08m
hand-fit limit. Lower-body/feet checks passed; the hand reach check did not.
Its raw result, complete1888-frame recording and consumed seed are preserved
separately. This partial scripted result is not a completed task or a model
failure.

The next version changes one target rule for **all four bags**: use the current
work-rotated visual envelope's top plus .02m, with world-X-max minus .025m
and world-Z midpoint unchanged. This is an **authored packing interaction
proxy above the visible envelope**, not a verified physical opening, simulated
cloth or contact. The mesh, scale, bag/source poses, chair/seat, .08m two-hand
fit limit and30s/2s work intervals remain unchanged. No height sweep or
per-bag success-dependent offset is allowed.

This target change raises the old approximate backpack goal by .280m, the
flat suitcase goal by .308m, cooler by .118m and toiletry bag by .094m; those
CPU dimension calculations do not establish actual reach. In particular,
reference02's backpack success does not transfer to the new target. All four
bags' actual two-hand fit, feet/seat/support, same-ID ownership and static
work intervals remain pending for this new version. A separate exact source
review and prospective run plan are required. The new version is a target-proxy
experiment, not an exact replay or success relabel of reference02.


## Interpreting contribution

Either actor may transport, so eventual household success alone does not prove
that Spot helped. Preserve actor-specific successful transports, actual native
completion time, human transport/idle time and invalid/repeated robot commands
for analysis. The scripted reference is one feasible authored example, not a
unique optimal action trace. These metrics have no learned reward here.


## Reference03 and the declared surface-grasp profile

Reference03 (seed106010002) stopped at250.496 native seconds /2506 video frames.
Five30-second item packings were committed (three backpack, two lunch-cooler),
and only the backpack was finished and delivered. The snack-cup pickup failed
at the **final** bounded arm/spine FK check:0.127m versus the unchanged0.12m
standing reach limit. The refinement ran; an initial-helper rejection was an
incorrect preliminary explanation. This is a reference runtime error, not a VLM
failure or a completed task. The raw failed attempt and consumed seed are kept.

The next declared profile uses the current local visual-AABB **top center** for
all twelve ordinary-item grasp anchors. The same anchor governs approach,
measured hand fit and held-item placement. All four bags retain their prior70%
height anchor. Both actors and both controllers use the same profile. There is
no extra target-height offset, per-object sweep, fallback, threshold widening,
layout change or retry of a consumed seed. These are kinematic visual proxies,
not physical contact or force-closure validation. The new profile still needs
its own full native reference; prior partial successes do not establish it.


## Reference04 and stationary PackStart

Reference04 retained five packing commits and one delivered backpack, but the
far-input snack cup again failed final standing FK (0.1355m against0.12m).
The uniform top-grasp change did not solve it; its failed raw evidence and
seed106010003 remain preserved. It is not a VLM failure or completed task.

R5 removes that additional standing pickup from **PackItem**, consistent with
the requested stationary packing depiction. Normal transport still uses its
standing reach checks. PackStart is an explicit kinematic table-to-hand
attachment after current table/support/ownership checks and final seated fit;
it logs before/after positions and displacement. It is not a successful contact
reach. Exact-ID native grasp ACK,30 seconds of measured unchanged seated hold,
release and exact membership are still required before hiding an item. The
person stays seated until a transport action requires standing. This new
profile needs its own native validation; previous partial success is not copied.


## Reference05 and one pose per bag

Reference05 completed ten item packings and delivered three bags. The first
seated toiletry-bag hold passed, but rebuilding that same work pose for the next
item failed the0.08m hand gate. The attempt ended at488.8 native seconds;
its complete raw trace/video, original source and consumed seed106010004 remain
preserved. It is not a completed-task or model result.

R6 reuses the already valid pose for consecutive PackItem/FinishBag intervals
for the same bag while the human remains seated. Current native pose, target
and bag transform must still match the saved readback within1e-5, and the current
seated audit must pass. This branch neither reapplies a pose nor reruns FK to
hide drift. A real human transport clears the cache; a new bag or seat residency
gets one existing fit. No layout, target, tolerance, duration or canonical-seed
search was added. The complete R6 primary-policy reference linked above provides this version's observed-case evidence. Other policy and model coverage remain separate.


## Historical R6 evidence and interpretation

The frozen R6 execution payload remains unchanged in the raw archive: source
`200724fd...`, definition`dcbde58a...`, layout`59d900e3...`, prospective plan
`2033297e...`. Later readiness fields in the current declaration/checklist are
post-validation metadata; their [explicit semantic-delta receipt](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/benchmark/evidence/family_livingroom_v3/reference06/post_validation_metadata_delta_v1.json) preserves the
original hashes and confirms that goals, assets, poses, mechanics, grammar and
private policies were not changed.

The original server video is
`outputs/family_livingroom_v3/reference06/family_livingroom_reference.mp4`.
It includes all30-second packing intervals. Its duration560.2 seconds differs
slightly from native simulation duration because it contains the initial frame.
No edited or generated scene replaces the native recording.

Only the observed primary-policy paths are validated. Physical contact/forces,
cloth or bag interiors, swept collision safety, exhaustive occlusion/readability
and real human participants are not validated by this reference. The exported
three-view public inputs are saved examples, not model generations. The old
version-specific `family_tasks`/`hsb inspect9501` compatibility API still exposes
v2; use this versioned declaration and its dedicated guarded launcher for v3.
