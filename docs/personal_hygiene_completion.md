# After-work personal care

This scenario is a person's own evening care routine. It preserves the existing
six tools and bathroom/bedroom layout; it is not dish or food washing.

The person brushes their teeth, washes their face, dries it and applies
moisturizer. Face washing precedes drying, and drying precedes moisturizing.
Brushing can occur before, after or between completed face-care blocks. Three
private adaptive preferences choose among currently feasible work; none is a
public future sequence or a unique correct robot plan.

| Tool | Initial home | Preparation/work location | Final location |
| --- | --- | --- | --- |
| Toothbrush | Oral shelf | Brush rest beside basin | Brush rest |
| Toothpaste | Oral shelf | Basin preparation area | Oral shelf |
| Rinse cup | Basin cup home | Reachable cup area | Basin cup home |
| Cleanser | Face-care shelf | Reachable cleanser area | Face-care shelf |
| Face towel | Bedroom linen home | Clean towel area, then used towel area | Used towel receiver |
| Moisturizer | Bedroom care home | Reachable moisturizer area | Bedroom care home |

The human's eight observed phases are paste dispensing, brushing, rinsing,
cleanser dispensing, face rubbing, towel drying, moisturizer dispensing and
lotion rubbing. Only one tool is held at a time. The brush stays supported while
paste is prepared; paste must be released before brushing and the brush before
the cup is used. A timer alone never completes a phase: same-ID ownership,
measured native hand/tool trajectory and current support ACKs are required.
These are authored gesture-level actions; fluid, oral contact and skin cleaning
are not simulated.

Spot may supply any available unclaimed tool, return a released finished tool,
or wait. The human can fetch missing tools or clear used ones too. Supply,
return and waiting may each be useful in different current states; the reference
heuristic is one feasible example. The full thirteen-command robot vocabulary
is public and static. Private preferences, future work, evaluator flags and
recommended actions are excluded from model inputs.

Completion requires all four work ACKs, the six original native IDs currently
released on their final supports, empty grasp managers and no pending work,
transport, claim or interaction lease.

## Native reference evidence

H22 completed one actual reference with the oral-first adaptive human policy:
all four work ACKs, eight phases with16measured samples each, six original tool
IDs released on their current final supports, empty grasp slots, and no pending
jobs, claims or interaction leases. Its owned environment closed without errors
and both owned processes exited. There were zero model calls and no training.

The unmodified movie contains1335consecutive frames from tick0through1334,
133.5presentation seconds and133.4measured native seconds. Transport CRC/all
manifest SHA checks and full CPU video decoding passed. Saved-coordinate motion
arithmetic and held-ID checks passed; model/native forward computations were
not rerun. Raw native phase images and the final three views were inspected.
Media remain external; hashes and attempt records are in
`benchmark/evidence/personal_hygiene_runtime_development_v1/status.json`.

This reference supplies tools first and lets the person return the used towel
to its low receiver. It is one feasible division, not a unique optimal answer.
The robot floor towel-return primitive remains unverified after preserved FK
failures. The thirteen-command public grammar is unchanged; global model
evaluation readiness and native readiness remain false until primitive coverage
is resolved. A subsequent user-requested Qwen27B development pilot made one
valid toothpaste-supply choice, then stopped on a different unvalidated robot
pickup FK path. It is an unscored runtime interruption, not a VLM task failure;
see [the pilot analysis](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/personal_hygiene_qwen_pilot_v1.md).

## Motor and visual scope

Transport uses the pinned native reach seed and bounded same-target FK. Robot
fitting has four fixed numerical starts,70updates each at most, bounded
backtracking and the original2.5cm fit and native joint limits. Huge continuous
joint sentinel limits are retained as evidence/command limits; numerical seed
angles use a current-centered one-turn span. Fitting is paused and failures
restore the actual starting arm and attachment. Executed reaching still uses
eight native interpolation intervals. There are no object-pose repairs.

Walking uses the actor's current connected floor island, fixed fixture corners
and declared radial detours around the observed other actor. Human tool returns
include real standing and walking to clear the workstation. Body care keeps its
floor/base fixed. Supported cleanser/moisturizer pump reaching may bend the
native three-spine chain; head-relative face/lotion rubbing stays arm-only.
The pelvis/legs and the existing foot, target and ownership gates are retained.

These are authored kinematic gestures. Skin/oral contact, fluids, balance and
forces are not validated. Visual inspection also found overlapping human/Spot
silhouettes during moisturizer work and brush/mouth/gaze alignment that needs
further refinement. Completion of this semantic reference does not certify
those visual or physical properties. Failed attempts and consumed seeds remain
preserved; they are runtime failures and are not counted as Qwen failures.

The H22 source CPU suite ran570tests with2expected skips; the care subset ran101.
Execution used only Pro6000 physical GPU0 under the shared lifetime kernel lock.
No reference rerun or new model run is needed to view the saved full movie.

## Later V24 development result

A separately authorized access executor and one model-free handoff check were
followed by one fresh Qwen27B episode. Its complete3679frame movie reaches the
current terminal after367.8native seconds. The model made64choices, repeatedly
supplied used tools, made no return command and then exhausted its generation
budget; the adaptive human finished cleanup. This is not an optimal demonstration,
paired speed comparison or proof that every public motor branch is supported.
The original H22 reference and all failed raw attempts remain unchanged. See
[the V24 result](personal_hygiene_access_v24.md) for exact counts and input limits.
