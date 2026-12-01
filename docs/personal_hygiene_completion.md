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

## Native implementation and current evidence

Transport uses the existing native reach motion, followed by bounded FK to the
same grip or rigid three-point placement target. Newly authored quaternion
controls are normalized; measured native evidence is never repaired. A target
is projected once onto the actor's current connected walking island. Fixed
fixture corners and eight declared points around the currently observed other
actor permit walking detours without changing named goals or object poses.

Care work uses a floor-anchored standing posture and arm-only gestures. For
transport, the native spine1–3 chain may bend along with the arm so that a person
can reach a low towel receiver. The pelvis, legs, base, task targets, seventy-step
fit budget and original 2.5cm hand gate are retained. The actual pinned URDF
places the spine above the pelvis, outside both foot branches. Runtime endpoint
and interval foot checks still apply. This is authored kinematics, not balance,
contact force or medical cleanliness.

After all four care blocks, the person first performs any available self-return,
then physically steps back from the workstation while claimed robot cleanup
finishes. This adds real walking time and no task credit. It applies to the
shared human behavior, independent of which private preference is selected.

The preserved H16 attempt completed brushing, washing and drying, then stopped
on a symmetric walking-access wait. H17 used the new radial path but stopped on
a low towel placement: arm-only transport refinement left a 13.9cm residual.
Their raw movies, failures, exact sources and consumed seeds remain immutable.
H18 passed the low towel placement with a5.1mm residual and same-ID release,
then stopped because the idle person occupied the next robot approach. H19
cleared that human access after tool returns; a robot towel placement exhausted
its single-start FK iteration budget. These runtime failures are not Qwen failures.

H20 retains the physical targets, joint limits and2.5cm fit criterion while
using four declared numerical starts and bounded backtracking. It permits up to
70updates per start/280total, keeps fitting paused, records every trial and
restores the actual starting arm/attachment on failure. The executed reach still
uses8native interpolation intervals. H20 also stopped on the floor robot towel placement; its four starts do not
prove that primitive feasible or establish the exact failure cause. The installed
continuous joint uses sentinel limits of+/-1e6. New seed angles are therefore
limited to a current-centered one-turn span; actual limits and measured
evidence are unchanged.

The next reference demonstrates one valid supply-first division with human
floor-towel cleanup. It does not mask model actions or alter the public grammar,
objects or ultimate goals. The failed robot primitive remains unverified and
model evaluation remains not ready. A complete reference/video is still pending.

The latest CPU suite ran569 tests with2 expected skips; the care subset ran100.
Saved-map PathFinder checks reproduce both blocked H16 routes and verify the
new clear paths against the recorded fixture and actor clearances. They do not
construct a Simulator or prove physical contact. Native readiness remains
false until the complete recorded reference and its visual QA pass.

Execution uses Pro6000 physical GPU0 under one lifetime kernel flock. All
reference runs have zero model calls; no training or teacher is involved.
