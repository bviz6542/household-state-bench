# Reusable task authoring rules

A task definition states what people want to achieve. A native reference shows
that the chosen assets, scene and human motions can actually support that work.
CPU contracts, reference demonstrations and model evaluations are separate
evidence stages. Copy `docs/templates/task_checklist.json` for each new task.

## Goal and scope

State one believable household objective, exact object-to-goal requirements and
the terminal current-state condition. Count logical objects separately from
unique mesh templates and supporting files. Include meaningful human work and
robot choices, rather than a list of object labels renamed as household work.
State explicitly which processes are semantic abstractions: rigid closed bags,
for example, do not provide simulated cloth, zippers or verified interior fit.
Do not require one unique robot answer when several actions can help.

Declare **capability** separately from a private controller's **preference**.
When either partner can carry a completed dish or clear a used tool, both must
have that action subject to the same current ownership and physical guards.
One reference's division of labour is not a permanent actor assignment or the
only complementary-action GT. Test a swapped allocation without changing the
ultimate goal. Use visible state changes, such as ladling soup into a released
bowl, as completion cues when dynamic readiness text is intentionally withheld.

List the native capabilities each transition needs, its prerequisites, the
acknowledgement that commits it, how it blocks/fails and what is logged. A label,
elapsed timer, hidden object or oracle state edit never independently completes
work. Native grasp, release, support, ownership and required semantic membership
must agree before a transition is acknowledged. Each physical move must be
performed by a named actor; never silently swap active bags or teleport items.

## Assets, rights and layout

Record original source URL, applicable license, original/prepared hashes,
modifications, metric scale, orientation, mass/collision assumptions and native
configuration. Preserve originals and attribution. Rights to an asset are not
proof of native compatibility. Audit the actual scene layout for support,
non-overlap, grasp/release, hand reach, seated work pose, walking access and
transport clearances. Verify that physical props remain visible and identifiable
from the chosen cameras. Record failed checks and unresolved issues.

## Human work and adaptation

Use a small finite human action vocabulary with clear observed boundaries.
Private policies may change bag priority, but a person working on one bag should
pick an appropriate item that has actually arrived and been released. Do not
force an invisible next-item order that deadlocks while another useful item is
available. Missing props or an invalid work pose produce an actual observed WAIT,
not timer-only success. Keep authored intentions separate from actual attempted,
completed and waiting events. Policy IDs and future sequences stay private.
Do not call a handful of authored examples training, held-out evaluation or
human-behavior generalization evidence.

## Observation and demonstration

The model receives exactly three camera images from the same simulation tick:
fixed bird's-eye, human-focused and robot-view. Freeze and document each camera's
meaning, transform and field of view. Include public mission requirements and
the complete static action grammar. Hide selected policy IDs, future human
actions, remaining plans, oracle readiness flags and evaluator answers. Showing
actual current reaching/packing behavior is valid; annotating a predicted next
action from the private controller is not.

Factual captions may only describe currently observed facts. A current-state
text-assistance condition must retain the same three images and record its
caption provenance. Native hidden-state text is a separate privileged diagnostic
condition. Demo overlays, arrows, progress counters and explanatory oracle
annotations belong to separately marked presentation frames, never the saved
model-input frames. Archive raw inputs and outputs separately from demo exports.

## Readiness and evidence

Use explicit stages: `DEFINITION_ONLY`, `CPU_CONTRACT_TESTED`,
`NATIVE_LAYOUT_VALIDATED`, `NATIVE_REFERENCE_VALIDATED`, `MODEL_EVALUATED`.
Checklist rows separately use `PENDING`, `PASS`, `FAIL`, `BLOCKED` or justified
`NOT_APPLICABLE`. A later stage needs linked run/config/source/asset evidence,
not a renamed status or successful unit test. Set `native_ready` only after a
native layout and complete reference execution are validated. Model evaluation
is a further stage. Do not overwrite historical reports with new definitions.

Before a reference run, freeze task version, asset/layout hashes, native versions,
private policy choice, seed, camera definitions, timings and action semantics.
Keep inference time and native simulation time distinct. Link actual native
exit evidence, raw frames, action acknowledgements and final-state audit. Report
failures honestly. Training, rewards and scores need separate authorization and
evidence; none is implied by task authoring or this pure reference state machine.

## Family travel reference contract

`family_workflow.py` is an implemented pure semantic reference, not a Habitat
execution. There are twelve remaining items, four nearby staged bags and a
seated human work table. Human work has four `SelectBag`, twelve `PackItem`, four
`FinishBag` completions plus conditional actual `Wait` intervals. Three private
bag-priority examples replace fixed next-item schedules for this reference.
The older eight-sequence catalog remains historical authored examples; it is not
the runtime selection mechanism or held-out test set.

The human explicitly grasps a staged bag, releases it at the work station,
packs any appropriate released available item, then grasps the completed bag
and releases it in a visible completed area. The robot can supply an item,
return an unpacked supplied item to its source, deliver a completed-area bag to
the entrance, or wait. Human and robot share object ownership through exclusive
claims; no actor can take an object reserved or held by the other. There is no
robot `ReturnBag` action and no automatic bag swap. Packing frees table space
only after an explicit successful commit; any native hide/representation change
must happen after that commit. A closed bag's membership is an explicit semantic
abstraction, not physical interior simulation.

`FamilyWorkflow(pack_seconds=4.0, finish_seconds=1.2)` uses simulation-time work
thresholds. Passing `pack_seconds=6.0` is allowed as a separately frozen setting;
no measured human timing or motion realism is claimed. `tick` alone never
completes an action. Every movement/grasp/release still needs adapter evidence.
The pure layer trusts those attestations and performs no native measurements.

Runner API sequence:

1. `private_next_step()` privately suggests the currently enabled human work;
   querying it executes and logs nothing.
2. `start_select(bag, evidence)`, native movement plus `ack_grasp`, then
   `select_bag(bag, release_evidence)` acknowledge actual bag selection.
3. Robot `supply_claim(item)` / `return_item_claim(item)` / `deliver_claim(bag)`
   reserve transport; `ack_grasp` and `ack_release` acknowledge native results.
4. `start_pack(item, evidence)`, native human `ack_grasp`, `tick(dt)`, then
   `commit_pack(item, bag, evidence)` establish explicit packing membership.
5. `start_finish(bag, evidence)`, native human `ack_grasp`, `tick(dt)`, then
   `finish_bag(bag, completed_area_release_evidence)` make the bag deliverable.
6. `observe_wait(dt, reason, evidence)` records an observed blocked idle interval.
   `current_progress()` and `private_audit_log()` are privileged runner/evaluator
   data. They must not be used as model inputs.
7. `public_facts(visible_object_ids, human_visible)` returns only selected current
   visible facts. Camera visibility is supplied by the adapter, not computed by
   the pure layer. Hidden packed membership and readiness counts are excluded.

Native integration and its [scoped evidence](family_native_reference.md) are
separate from these pure contracts. One primary family reference has now passed;
other policy/layout variants and model evaluation require their own evidence.

## Check what the model can observe before explaining a failure

List global task mechanics separately from the hidden human variation: capacity,
slot reservation/release, exclusive ownership and what WAIT advances. Record
whether time/decision budgets are public. Version an information control instead
of silently adding a missing rule to an earlier run.

Inspect the actual exported image triplets at meaningful decision boundaries.
A projected ID near a table does not establish visible support, and an internal
active object or reserved slot is not visual ground truth. Mark hidden hands,
partly occluded surfaces and uncertain identities explicitly; either improve a
public camera rule or declare the intended partial observability and memory.
Do not assign a definite visual error to an unscorable question.

For a small observation diagnostic, freeze source PNG/ACK/event boundaries and
independent annotations before reading the new responses. State whether the
reference was inspected by an assistant or a person. Keep strict output-format
failures, qualitative raw claims and task outcomes separate. The
[family selected-frame probe](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/family_observation_probe_plan.md) is a worked
example, not a task-performance score or a template for revealing hidden GT.
For changing appearances, preserve actual raw pre/post images as well as the
full video; [dinner's current gate](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/dinner_meal_cue_run04.md) illustrates why a
successful scripted rollout does not establish cue readability.

## Animate the actual manipulation boundaries

Reuse the native reach motions for approach, grasp, lift, lower, release and
retract. Keep the same native object through these phases. An attachment API
call alone is not a visible pickup, and a position setter is not a placement
animation. Separate preparation/return time from qualified task work; a finished
work timer still needs current release and support evidence before committing.

Check shoulders, elbow direction, forearm rotation, wrists and fingers as well
as endpoint error. Fit a tool's actual blade/bowl landmarks, not just its wrist
target. Calibrate tool grip from the native palm instead of forcing a generic
tool rotation through an unnatural arm. Inspect rendered hand closeups and a
complete rollout; CPU pose tests do not establish visual quality. Version these
changes as an explicit motion profile and retain earlier replay behavior. The
[Dinner V9 profile](dinner_human_motion_v9.md) documents this authoring work and
its remaining validation separately from model evaluation.

Qualify work poses from the actual navigable stance and heading reached by the
preceding skill. After changing SDK yaw, reapply the planned ground position
and measure both its displacement and its distance to the navmesh. Follow a
staged fixture with an actual walked connection. Test every declared material
with its dimensions and grasp geometry, and preserve invalid samples for diagnosis.

Keep a held work handoff separate from the supported surface used for release.
Compute placement height with the payload's current rotation. Use meaningful
spatial and angular error budgets, and bound each controller phase with native
simulation time. A stalled turn or invalid work pose is an execution error;
record it separately from a model's semantic task failure.

