# V3: preserve full native collar and shoulder offsets

The first V2 motion probe ended on a clock-phase integration error. The next
probe reached source frame42 before the unchanged5.5cm collar/shoulder gate
rejected its right collar residual0.0553571m. Hand, elbow, feet, knee and
shoulder/head-direction measurements reported at that boundary were within
their separate gates. Both raw attempts remain separate; neither is a complete
new deadlift or session result.

The V2 transverse target constructor retained a symmetric span and only the
mean centre's along-torso component. It discarded the native centre's forward
component and individual left/right asymmetry. Using the saved actual R28
initial anatomy, a neutral command reproduces these target errors before any
new FK execution:

| Named point | V2 neutral command error | V3 neutral command error |
| --- | ---: | ---: |
| Left collar | 8.13mm | 0 |
| Right collar | 20.74mm | 0 |
| Left shoulder | 40.28mm | 0 |
| Right shoulder | 56.81mm | 0 |

These are target-construction errors, not a claim that a native neutral sample
failed by those amounts. A native optimizer may partly compensate by moving
other joints. The historical motion02 initial-anatomy equivalence and exact
failure rows need their own raw links before claiming an exact failure replay.

`full_native_transverse_targets` constructs an initial intended forward/up/right
basis around the actual head-to-pelvis axis and the known fixed heading. It
expresses **each individual** collar/shoulder offset from initial spine3 in all
three coordinates. The desired bend frame then carries that full offset as a
rigid anatomical command. It averages no left/right geometry, rescales no
anatomy, and projects no measured native matrix back onto a rotation.

The new `NativeSessionRetargetV3` subclasses the frozen V2 fitter. Its copied
`_fit_target_bundle` differs only at the mapping-function call. The solver,
objective weights, hand/foot/sole criteria, shoulder/head12degree gates and
5.5cm collar/shoulder residual gate are unchanged. New profile metadata makes
the change explicit. V2's source file and failed native raw results are intact.

Three new CPU boundaries pass: exact neutral/asymmetric anatomy reproduction,
full fore-aft preservation under a37degree bend, and scene yaw/translation
equivariance with degenerate-frame rejection. The169source poses'338new
shoulder-to-hand targets stay inside the reference anatomy's scalar upper
reach bound, minimum margin13.88mm. That bound is not native joint-limit,
FK, force/contact or visual evidence.

[CPU report](evidence/exercise_session_motion_v3/cpu_full_offset_contract.json)
links the source/proof hashes. Actual full native fitting, video quality and
the other exercises remain pending until their separate execution evidence.
