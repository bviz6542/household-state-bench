# Four-exercise session: CPU workflow and adapter contract

The new `home_exercise_v2` definition follows the user's four exercises:
barbell deadlift, dumbbell arm curl, kettlebell goblet squat and yoga on a
pre-laid mat. Rest, a water break and towel use occur between exercises. This
version is a new task/runtime condition; the old v1 movies, failures and 27B
results remain unchanged and do not validate it.

The primary collaboration question is whether the robot leaves an unfinished
exercise's equipment alone, even when it is temporarily released onto a
support, while preparing other useful equipment and returning equipment whose
exercise is actually complete. Both partners can perform every movable item's
supply and return. A reference's chosen allocation is a preference, not an
exclusive actor permission.

## Current scope

The pure workflow and twelve CPU boundary tests are implemented. Native asset
placement, the four motion profiles, torso-facing appearance, actual transport,
the complete uncut reference and new model runs remain pending. This module
never imports Habitat, moves an object or measures physical success.

Default work is one three-unit set per exercise: three complete repetitions
for the weight exercises and three qualified pose segments for yoga. Minimum
native work intervals are 16.8/12/12/14 seconds respectively; these are authored
protocol values, not measured human norms. Defaults also require one observed
four-second rest in each of the three between-exercise gaps, one water break
and one towel wipe. The constructor accepts explicitly frozen counts/durations.

An exercise-internal pause is different from a between-exercise recovery. The
unfinished exercise and its use lease persist during its internal rest. A native
test should include a released, supported prop during such a pause; merely
keeping it held would not test the difficult visible boundary.

## Identity, ownership and failures

`ExerciseSessionWorkflowV2` tracks separate `claim`, `held_by` and `use_lease`
fields. A transport claim belongs to either named partner. An exercise-use
lease belongs to the ongoing human work and survives an intermediate release.
It ends only after the whole exercise's qualified units, final release and
motion evidence have been committed. Native IDs bind on the first measured
work/grasp acknowledgement, or may be supplied explicitly in the constructor;
every later acknowledgement must use the same integer ID.

`claim_transport(actor, action, key)` returns the target public zone. Both
actors use exactly the same semantic guards. Physical reach, route and current
actor clearance must also be checked by the native adapter. A universal
"human must first leave and then come back" condition is deliberately absent:
it would unnecessarily obstruct the person's own clearing capability.
`ack_work_departure` records real clearance without making it a fake role gate.

Invalid command attempts create an event but do not mutate object ownership.
`ACTIVE_USE_LEASE` identifies interference with unfinished exercise/recovery;
`early_clear_attempt=true` specifically records a requested premature return.
`OBJECT_OWNED`, `ALREADY_HOME`, `ALREADY_STAGED`, `EXERCISE_COMPLETED` and
`USED_TOWEL` are separate rejection categories. `actual_native_violation` is
**null**, not false: the pure layer has not measured the world. A semantic veto
is not evidence that the robot voluntarily refrained from an early clear.
The runner must separately log model attempts, any native command issued and
measured grasp/displacement violations.

## Adapter call sequence

All object acknowledgements carry `actor`, `object_id`, exact `native_id` and
`same_native_id=true`. The booleans below are required adapter attestations,
not values that this pure module computes.

1. `advance_clock(actual_native_seconds)` is monotone and commits nothing.
2. `claim_transport(actor, 'SUPPLY_ITEM'|'RETURN_ITEM', key)`, followed by actual
   reach/grasp and `ack_grasp`: `grasp_verified`, `hand_fit_verified`.
3. After actual named-actor movement and release, call
   `ack_transport_release(actor, key, zone, evidence)` with `released`,
   `supported`, `hand_empty`, `route_verified`, `at_declared_target` and the same
   `zone`. Native failure must remain a failure; do not synthesize the ACK.
4. `begin_exercise(kind, evidence)` requires the same item released at its
   work station, plus `supported`, `reachable`, `work_pose_verified`.
   The finite kinds are `DeadliftSet`, `ArmCurl`, `GobletSquat`, `YogaSequence`.
   The mat remains fixed and is not grasped or swapped.
5. Weight work calls actual human `ack_grasp`. For each complete observed
   repetition/pose segment, call `record_repetition(rep, evidence, set_index=1)`.
   Evidence names `exercise`, `set_index`, `repetition` and confirms
   `complete_cycle_verified`, `motion_path_verified`, `feet_verified`,
   `torso_facing_verified`, `required_ownership_path_verified`.
6. An actual intermediate floor/support release uses
   `ack_work_release(key, evidence, final=False)` with `zone` equal to its work
   station and `released`, `supported`, `hand_empty`, `at_declared_target`.
   `pause_exercise(reason, evidence)` needs `work_pose_verified`;
   `resume_exercise` needs an actual positive native interval and
   `native_interval_observed`, `work_pose_verified`. Regrasp the same object
   before continued held motion. None of these releases the exercise lease.
7. After the last physical release use `ack_work_release(..., final=True)`.
   `commit_exercise` needs the complete ordered units and minimum native
   interval, then current `released`, `supported`, `hand_empty`,
   `all_samples_verified`, `motion_path_verified`, `feet_verified` and
   `torso_facing_verified`. Yoga uses the supported fixed mat and no tool grasp.
8. `begin_recovery(kind, evidence)` accepts `Rest`, `DrinkWater`, `TowelWipe`.
   Rest requires `actor='human'`, `recovery`, `work_pose_verified`,
   `feet_verified`. The other recoveries also name the staged prop and have
   `supported`, `reachable`, `work_pose_verified`. Actual grasp/path/release uses
   the same ACKs above. `commit_recovery` requires the native interval,
   `motion_path_verified`, `feet_verified`, `hand_empty`; drinking additionally
   needs `visible_tip_verified`, wiping needs `face_wipe_path_verified`, and
   both need current same-ID release/support. No liquid, cap, cloth or sweat
   physics is implied.
9. `terminal()` checks current semantic work, recovery and object ownership.
   It is not native success. `current_terminal(evidence)` additionally requires
   freshly read `current_native_state`, `both_hands_empty`, `no_pending_jobs`
   and each item's exact ID, `released`, `supported`, `at_final_target`.
   A later wrong current pose returns false even after an earlier pass.

There is no automatic claim cancellation after an adapter failure. Preserve
that failure and pending ownership in the stopped trace rather than silently
retrying, teleporting, releasing or awarding partial work.

## Public and private boundaries

All five movable IDs are always in both supply and return syntax; WAIT is
always in the static public language. Legal commands can fail current guards.
The model does not receive the helpful-action set or a state-dependent mask.

`public_facts(visible_ids, human_visible)` only returns visible current support,
holder and visible current action. During an exercise-internal pause the action
may be `Rest`; it never reveals the hidden remaining repetitions or active
lease. Visibility is supplied by the adapter, not calculated here. The default
image-based model condition does not add this optional current-state text.
`private_audit`, `private_helpful_actions` and `choose_private_work` are runner/
evaluator tools. They contain no guarantees of physical feasibility and must
never be serialized into model requests.

The protocol permits several helpful preparations/returns. The private human
priority only suggests currently enabled work. When an item is missing, the
person can self-supply, perform another enabled work or record an actual
blocked interval; there is no forced idle designed to manufacture robot benefit.

## CPU checks and remaining evidence

The twelve new tests cover released-pause early clearing, incomplete work despite
elapsed time, multi-set ownership, both actors preparing/returning every movable
item, swapped complete cleanup allocation, current-state regression, exact-ID
and route ACK failures, two props aliasing one native ID, multiple useful preparations/static-language privacy,
distinct recovery gaps and drinking without a real grasp/path/release.
The recorded author evidence is
[`contract_test_evidence.json`](../benchmark/scenarios/home_exercise_v2/private/contract_test_evidence.json).
No native, model or training execution is claimed by these CPU tests.

The new checklist leaves asset-native fit, torso visual quality, all navigation,
actual same-tick input images, full reference/video and new Qwen results pending.
Only ROOT owns native integration, packaged-resource synchronization and git
publication; older frozen scenarios and runs are untouched.
