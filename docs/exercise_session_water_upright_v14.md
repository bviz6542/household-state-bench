# Water-home goal protocol V14

V14 explicitly expands the water bottle's old single-quaternion home actuator
goal to upright poses with unrestricted heading about world vertical. It adds
a new common upright terminal check, applied to both actors and reference/Qwen.
The original canonical member remains allowed. This is a prospective benchmark
protocol change, not a mesh symmetry claim or a reinterpretation of failed009.

For canonical rotation Rc, the operational body-up vector is Rc.T times worldY.
It is not an assertion that native bodyY is verified meshup. The original CC0
bottle authoring, manifest and config declare meshY up; the existing native
body/source map remains operational/provisional with FRAME_BOUND and strict
native authority false. A LEFT world-Y yaw preserves every canonical world
point's height for any fixed body/mesh map. Actual XZ clearance, support and
collision checks remain necessary; no global contact or force proof is claimed.

After the existing actor-facing method actually returns complete, one member
is bound from the current held rotation. With M=Rheld Rc.T, the angle is
atan2(M02-M20, M00+M22). A hypot no greater than1e-12 selects canonicaltheta0
before fitting; this is an IEEE tie convention, not a physical error tolerance.
The getter never selects before facing, and a failed fit cannot select again.
The canonical body position is unchanged. Robot attachment K remains exact;
human measured body contacts and the original native_keep_T law remain intact.

The original robot regular V9 solver and its .075m/.014Frobenius acceptance
are unchanged. The old robot branch reads the layout directly, so V14 supplies
the once-selected job-local EE goal to that original solver without swapping
shared layout or writing an object pose. A separate outer adapter row records
old canonical/selected body goals and the derived EE target. V9's legacy raw
canonical_target_and_regular_gates_unchanged flag is retained verbatim and is
explicitly not evidence that V14 kept the old fixed6D goal contract.

The new final water check uses actual raw native rotation against the common
upright family, independently of any actor's selected job member. Minimum
Frobenius error must be no greater than.014, the retained regular motor bound.
This is ANDed with original native body-position membership.08m, current
same-ID support/release, empty hands, no claims/leases/jobs and V11 bar C2.
V13's pending-job drain remains. A semantic-terminal upright backend violation
is unscored; malformed native rotations are not silently projected into SO3.

The same public base mission in repository and packaged resources now states:
"Return the water bottle upright to bottle_home; its heading around world
vertical is unrestricted." Its UTF-8 prompt hash is updated atomically. The11
commands, model budget, private human policy, capabilities and other props are
unchanged. No parking, regrasp, arm-retract or solver repair is added.

One approved source-only CPU fit on the saved1726 initial q/base/K passed for
this prospective analytic member: .555mm/.006737Frobenius in23 iterations of
the original V9 solver. That call is preserved and not replayed by these tests.
It is not an actual placement, support/release, full reference or Qwen result.
Fresh native/current-terminal/video validation remains pending.
