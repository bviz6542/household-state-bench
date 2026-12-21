# Public-mechanics audit and prospective information control

The original v2 neutral prompt states the mission, bag assignments, public
regions and action grammar. It does **not** state the two-slot supply capacity
or that the simulated human completes one bag before choosing another. V3 keeps
that exact neutral prompt while separately adding privileged current-state
measurements. Thus privileged state assistance alone does not correct the
omitted global human/workstation mechanics.

The observed earlier WAIT loops and task failures remain actual pilot outcomes.
They cannot yet be attributed solely to deficient cooperation reasoning:
uncertainty about these task-defined mechanics is a possible confound. This
audit neither asserts that the omission caused a particular response nor
predicts the result of a corrected prompt.

## Actual shared contract

| Mechanic | Implementation evidence | Scope |
| --- | --- | --- |
| Two item supply slots | `native_family_world.py` initializes `input_slots=[None,None]`; `native_family_qwen.py` rejects Supply when no slot is free | Same world and dispatcher for all three policies |
| Slot reserved during supply and packing | `FamilyReference.start_transport` reserves a slot for a Supply action before transport; `advance_pack` frees it after successful native packing commit | An item can be held by the human while its slot is still reserved |
| Returned item frees its slot | `FamilyReference.release_transport` frees it after actual ReturnItem release at source | A factual action effect, not a recommendation to return a particular item |
| Bags use no item slot | SelectBag/FinishBag/DeliverBag do not reserve the two SupplyItem slots | Bags and ordinary supplied items have different roles |
| Human works on one bag until finished | `FamilyWorkflow.start_select` requires no active bag; `finish_bag` clears it only after completion/release; `private_next_step` keeps the active bag until all its members are packed | The three policies vary bag priority, not this rule |
| Human packs only active-bag items | `available_for_human` filters `BAG_MEMBERS[self._active_bag]`; `start_pack` requires that availability | The human does not switch bags just because another bag's item arrived |

The finite capacity is a native adapter constraint, not an extra capacity check
inside the pure `FamilyWorkflow`. Describe **reserved slots**, not simply visible
loose objects on the tabletop: an item in the human's hands, or an inbound
supply, can still occupy a slot. Timings, physical layout, robot skills and human
policies are unchanged by making these global mechanics public.

## V4: new, not run

`inference_protocol_v4.json` is a separate source/packaged clone of v2. It keeps
the same identity-captioned three images, sixteen objects, twenty-nine actions,
goal, bag assignments, regions and role definitions. Only this two-sentence
`PUBLIC MECHANICS` appendix is added to the neutral prompt:

> A supply action reserves one of two item slots until that item is successfully
> packed or returned; bags do not use these slots.
> The person works on one bag at a time, packs only items assigned to that bag,
> and finishes it before selecting another bag.

These are invariant rules shared by all three authored policies. They disclose
no selected human order, next bag/item, current membership/counts, readiness
flag, suggested action or conditional recovery strategy. More than one helpful
robot action can remain valid. The appendix does not change the physical task
or turn the pilot into a uniquely prescribed action sequence.

**V4 was authored before any control model run.** V2/V3 files and past outputs are
preserved. No source of the preceding diagnostic batch was changed while it
was active. Bind and freeze this new information
condition only after that batch exits; analyze it separately from both the
identity-only baseline and the privileged native-state diagnostic. A future
difference would test information availability, not demonstrate RL learning or
benchmark-wide generalization.

## Prospective runtime binding

After the preceding batch exited, source support for an explicit v4 override was
added without changing the original prospective v4 JSON bytes or prior outputs.
Use controller config `protocol_version: "v4"`, `condition: "identity_captioned"`
and `observation_assistance: "none"`; the single worker accepts
`--protocol-version v4`. Other v4 observation conditions are rejected. With no
override, existing image/caption evaluations still select v2 and the distinct
native-state diagnostic still selects v3.

V4 exports the same three images and appends only its static public-mechanics
text. It supplies no native current-state facts, sidecar or privileged condition.
The controller freezes both v4 JSON copies in addition to the existing twenty
execution sources (twenty-two pins), and the worker records/snapshots the chosen
protocol. Source support is not a model result; register any subsequent actual
run separately with fresh seeds and a new output directory.

The declared control is `configs/family_qwen_public_rules_v1.example.json`:
fresh seeds 104610061–104610063, separate output
`outputs/family_qwen27b_public_rules_v1`, and the same checkpoint, GPU-tested
runtime, three authored policies and 64-decision / 500-native-second limits.
The protocol JSON's `NOT_RUN` / `NOT_BOUND` fields describe its preserved
authoring snapshot; actual launch/result receipts are the execution record.

This control does not resolve every information limitation. WAIT advances one
native second, rejection/invalid-output cooldowns also advance time, and the
64-choice budget is not stated in the prompt. Feedback is only the last eight
own ACKs. Identity captions use native projected positions without independently
verifying occlusion; execution errors can reveal current preconditions. Thus
the baseline and this control are image-based with identity/location and real
ACK assistance, not pure RGB-only perception tests. Supplying a later bag's
item may be useful staging; only the actual blocked queue and subsequent trace
justify an observed recovery-failure description.

## Actual launch and completed result

The separate controller started on Pro6000 GPU0 after the diagnostic's parent
and server exited and its kernel lock was released. Its owned model server
loaded in 6.40 seconds. First actual saved model responses and the first
exported request were inspected: v4 `identity_captioned`, three image groups,
both public rules present, no native-state text, `privileged_current_state=false`.
The [original launch manifest](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/family_public_rules_v1_launch/launch_evidence_manifest.json)
binds eight copied config/source/startup/input metadata files. PNGs and raw
requests remain external. These files establish launch rather than task success.
The batch subsequently completed 192 actual calls and 0/3 tasks, with
WAIT60/55/54 and rejections1/7/8, no invalid output. See the
[separate result and limitations](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/family_public_rules_v1_results.md).
Original launch and authoring snapshots remain unchanged.
