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

## Current implementation and evidence

The H5 reach profile uses the one existing native authored reach seed, bounded
same-target FK and eight actual transition intervals. Transition foot proxies
are checked against their measured start/end envelope; the static work foot
predicate remains separate. H6 framing derives a camera anchor from the actual
head and both hands. Viewer labels are reduced to current tools, actors and key
locations; saved model identity labels and static prompts are retained. The
Native3.9 placement API repair uses `Matrix4.transform_vector` for rotation-only
bounding corners instead of an unsupported `Matrix3 @ Vector3` binding.

H6 stopped before Env construction because a reused family towel mesh was
missing from its new deployment. H7 passed initialization/reach and stopped at
tick43 on that vector-binding error. Their source, cases, seeds and raw records
remain preserved. These are runtime/deployment failures, not Qwen failures.

H8 exposed a symmetric walking-access wait and was explicitly interrupted as
a debug run. H9 used bounded current-actor detours and recorded all six tool IDs
in a fixed whole-house view, but stopped at native tick50 because accumulated
float32 walking rotations exceeded the unchanged rigid-matrix gate. Hand fit
itself was within tolerance. Those runs and raw outputs remain preserved.

The current source normalizes newly authored walking offset and spherical-joint
control quaternions before native application, and builds absolute requested
heading/ground controls in the pinned SDK convention. It does not normalize
measured native evidence or relax fit, foot or terminal gates. A Native3.9
Magnum-only300-composition check passed (maximum nonrigidity3.94e-7, ground
readback error2.40e-7m). This is numerical interface evidence, not a completed task.
H11 passed those earlier matrix boundaries and actually released toothpaste
and the cup at their preparation supports. It stopped at98ticks because an
aggressive3-second blocked-route diagnostic interrupted ongoing human transport.
The next motor waits while the other actor's actual base or hands are moving;
it diagnoses a static access stall only after120unchanged intervals and WAIT.

Care work now has a separate standing-pose control: one measured world-vertical
render offset aligns the feet, preserving the SDK navigation base, all object
poses and current targets. The body enters this stance over8real intervals;
then only named collar/shoulder/elbow/wrist joints perform care. Full-body native
reach remains available for low-source transport. ActualNative3.9 matrix binding
checks confirmed the vertical composition/base identity, but new care FK and
contact still require actual execution. H12 stayed CPU-only; H13 is staged.

The previous full local CPU suite passed551tests with2expected skips; the
current care-specific suite passes84tests. Native readiness,
complete reference video QA and Qwen27B evaluation remain pending.
Only Pro6000 physical GPU0 is used under the shared lifetime kernel lock.
No training, teacher or model inference is part of this reference-only run.

H13 stopped on an API inventory error (Spot has one effector, the human two);
H14 passed that boundary and brush delivery, then selected a disconnected
raised navmesh island near the bedroom towel. The current motor projects once
onto the actor's actual connected walking island at ground height. The saved
map reproduces the old unreachable island2 and a15.13m reachable floor route
on island0. Objects, work goals and success tolerances remain unchanged. H15 is
staged; it has not established a completed reference or model result.
