# V4 rest-relative native body and facing commands

V3's actual motion03 probe stopped at source45 with collar residuals
68.67/64.85mm above the unchanged55mm gate. Its raw initial anatomy and rejected
pose are preserved. It is not a complete new deadlift or a VLM failure.

Two related command inconsistencies were found upstream of the optimizer.
The legacy body retarget kept each native segment's length but replaced its
direction with the source skeleton's absolute direction. Even source0 therefore
did not reproduce the actual native neutral posture. The facing marker was
calibrated to the known initial world forward/right, but its desired frame used
an absolute anatomical segment axis. Switching positions to an actual native
neutral without also transporting that calibrated frame would itself command
13.679degrees of initial head rotation, above the existing12degree gate.

Using **motion03's exact saved initial native anatomy**, source0 command errors
were:

| Point | Old absolute-direction command | V4 rest-relative command |
| --- | ---: | ---: |
| Left knee | 117.86mm | 0 |
| Right knee | 76.44mm | 0 |
| Spine3 | 42.99mm | 0 |
| Neck | 39.49mm | 0 |
| Head | 77.86mm | 0 |
| Known initial head forward | 13.679degrees injected | 0degrees injected |

V4 applies each source segment's **initial-to-current relative bend** to the
full actual initial native segment vector. Source pelvis displacement and
original bar/hand paths,505source frames/169control samples/16.8seconds remain.
Chest-attached collar/shoulder offsets and chest-facing markers share the same
relative spine3-to-neck command frame. Head-facing markers transport the known
initial facing by the relative neck-to-head frame. This keeps native rest
curvature and asymmetry; it does not force the avatar to become the authored
source skeleton.

Generic work targets use the same principle: zero drop/pitch reproduces the
actual initial native anatomy. Pitch rotates actual native torso vectors;
lowering the pelvis uses actual leg lengths and the admitted initial knee
bending plane. An explicit authored head anchor provides direction while
retaining native neck-to-head length. It is not a measured mouth landmark or
a correction of a rejected native pose.

`NativeSessionRetargetV4` is a new opt-in class. The V3 numerical fitting method
is copied unchanged except two command-construction calls. All solver weights,
iterations, hand/feet/sole criteria,55mm collar/shoulder gate and12degree
shoulder/head gates remain. V2/V3 source and failed attempts are untouched.

Four new CPU boundaries pass: exact native neutral body reconstruction,
relative bend plus scene equivariance, neutral calibrated-facing consistency,
and generic neutral/tiny-drop continuity with native head length retained.
The338new shoulder-to-hand target distances are within the same reference
anatomy's scalar upper reach bound, minimum margin27.95mm. This is not native
FK, joint-limit, collision, force or visual evidence. Actual continuous native
fitting remains pending until a separately frozen fresh probe is executed.

[Exact CPU evidence and raw links](evidence/exercise_session_motion_v4/cpu_relative_body_contract.json)
include the motion03 source45 rejection without relabeling it. They demonstrate
the command inconsistency and its neutral correction, not an independently
replayed complete causal explanation or successful new full task.
