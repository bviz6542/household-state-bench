# Benchmark protocol

This page preserves the historical final-state protocol (`--legacy`). Current
9501 instead uses the [four-bag packing definition](family_travel_packing.md),
with supply/packing/delivery dependencies and private human sequence declarations.

This preview preserves the supplied household-state final-state protocol.
The changed task/asset definitions are CPU-validated authoring blueprints;
native scene and episode validation is pending.

| Item | Fixed contract |
| --- | --- |
| Cases | Five themes, IDs 9501–9505, in the new refinement suite |
| Objects | 12 real movable instances per case: 10 ordinary objects and 2 open rigid bins |
| Success | 12 current on/inside relations, 2 exact bin-content sets, and both partners' empty hands: 15 predicates total |
| Public actions | `MOVE object_id furniture_id`, `PACK object_id bin_id`, `WAIT`, `FINISH` |
| Action candidates | All 12 objects can MOVE to every declared destination; all 10 ordinary objects can PACK into either bin |
| Actor/order | Either partner may perform an action. No required actor or mandatory ordering of independent actions |
| Human | Four private declared priority actions, skip achieved goals, respect current exclusive ownership, use the original retry policy |
| Budget | 48 robot choices, 12,000 native ticks; inference pauses simulation |
| Termination | All current physical goals plus empty hands, or immediate robot FINISH without a human grace period |
| Reference | Privileged scripted reference uses the private human plan; not an equally informed policy baseline |

Goal satisfaction is recomputed from the current native state and can regress.
The task is not solved by matching the reference action sequence. A bin must
contain exactly the specified objects, with real geometric containment and
native inside predicates; its contained rigid objects are carried using the
original kinematic relation tracking. This is not contact/force validation.

Packing can occur before or after moving a bin. If an action fails while an
object is held, MOVE/PACK may complete placement of that same object; a new
object cannot be picked while the gripper is occupied. The public menu does
not hard-code which partner should do which goal.

## Robot observations

The model receives the public goal/action menu, current factual captions,
actual own feedback and one to three actual temporal mosaics, current and
approximately 40/80 ticks earlier. Each mosaic combines birdview and external
close views of the robot and human. These are external monitoring views, not
an egocentric robot camera.

Captions may identify current object position/support/inside/held status and
the partners' current action. Private future human priorities, complementary
ground-truth recommendations, score/goal flags and recommended actions must
not appear in model prompts or pixels. Authoring files containing the human
plan are private evaluator input; use the public projection for the policy.

The imported original Qwen configuration is `qwen3.8-27b`, revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, temperature 0, top-p 1, maximum 256
output tokens, thinking disabled. A short emitted sentence is not an internal
reasoning trace. This repository does not download or execute the model as
part of CPU validation.

## Scope of this revision

This revision changes meaningful object identity and final arrangement while
keeping the above contract. Prior timed cooking, washing, installation,
typing, hidden packing, actor-only delivery and queue-capacity experiments are
not success gates here. No historical rollout result or old episode pose is
reused as evidence that a changed case is native-ready. The preview has no
new native seeds or performance results.
