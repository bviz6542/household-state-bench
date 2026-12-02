# Parent-aware native torso commands (V5)

The preserved native URDF attaches `spine1` to `pelvis`, then `spine2` to
`spine1` and `spine3` to `spine2`. A spherical joint can rotate its descendant
offsets but cannot move its own joint origin. V4 rotated the entire measured
hip-midpoint-to-spine3 vector, including the root-fixed spine1 offset. At the
failed deep bend that requested a spine3 position outside the remaining two
native spine segments' reach.

V5 retains the actual initial spine1 origin plus the original root translation.
The source pelvis-to-chest relative bend rotates the native spine1-to-spine2
and spine2-to-spine3 edges individually. Native spine3-to-neck and neck-to-head
edges retain their respective source relative bends. The same parent pivot is
used for authored curl, squat, yoga and recovery commands. The known initial
chest/head facing and full native collar/shoulder offsets remain from V4.

The solver, weights, acceptance thresholds, bar shape, source hand trajectories,
169-sample clock and three-repetition source sequence are unchanged. The V5
fitter inherits the V4 fitting method rather than copying or retuning it.

For original-source deadlift samples, an elbow postural target rotates each
actual native upper-arm bone by the source shoulder-to-elbow relative bend.
It does not reconstruct an exact two-link intersection from nominal shoulder
and hand commands: some of those nominal pairs differ by up to about 42 mm
while the final FK tolerances still allow a valid compromise. Original hand
targets remain unchanged, and the actual fitted hand, shoulder, elbow, head
and foot gates must all pass. A nominal upper-arm posture is not an actual
grasp or native FK success receipt.

This correction and its CPU geometric evidence do not certify native FK,
collision clearance, full motion continuity or video quality. New native
execution and actual rendering remain pending. V2--V4 source and failed raw
records are preserved.
