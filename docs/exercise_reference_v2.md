# Exercise v2 execution successor

**Current outcome:** [R28 complete native reference](exercise_reference_r28.md)
passed all three human works, five robot transports and the current terminal
state. Its uncut 564-frame movie fully decodes; ROOT raw/selected-frame review
passed. A later [27B pilot](exercise_qwen_pilot_v2.md) returned17responses before
an unvalidated human-source-reach runtime interruption; it is not a task failure
score. Other private variants remain NOT_ATTEMPTED.
The development notes below preserve earlier prospective and failed-run states;
their “pending” statements describe those historical revisions.

## Current exercise completion work (December 2, KST)

The dedicated root launcher is `scripts/run_exercise_reference_v5.py`; its
source/layout revisions are isolated on Pro6000, preserving all old failed runs.
The original 2.2m barbell, original 505-frame three-repetition resource, four
props and goal remain unchanged. R13 passed all 169 native motion samples, actual final bar release and one block
transport. The complete reference remains pending; its later towel placement
stopped at the unchanged native joint/release gate.

The current authored corrections are:

- separate native navmesh coordinates from actual robot ground coordinates;
- apply one measured humanoid sole offset using the installed SDK's complete
  `base @ inverse(offset_transform_base) @ offset` composition, then verify
  the actual feet and unchanged navmesh base;
- retain the original source hand path with a native-rest correction that fades
  to zero at the original shaft anchors;
- scale pose-fitting residuals by their existing hand/foot/body tolerances, so
  equal fractions of each gate receive equal objective weight; all measured
  acceptance limits remain unchanged;
- face actual manipulation targets, use bounded native arm FK, explicitly lift
  held equipment, and check the complete retained bar's sampled carry sweep;
- use one frozen detour around the occupied lift area; reuse its actually
  traversed point for linen access, and place the common staging approach at
  the two public tool targets’ XZ centroid plus 0.6m in X;
- keep fixed floor measurement anchors independent of those approach points,
  so changing a walking destination cannot move props to a different height;
- copy the walking controller’s Matrix4 input, preventing its internal forward
  update from translating the admitted human path a second time;
- preserve native path XZ coordinates while its final human leg reaches the
  measured support height; a thin rug changes physical support without changing
  the already built navigation map;
- depict towel reach, raise, wiping, lowering and recovery as separate measured
  native phases. A released towel stays reserved until the observed completion;
- archive all same-tick public views separately from the viewer-only progress.

These are authored runtime/visualization changes, not model training or learned
improvement. Native joint limits, hand/foot/support gates and source geometry
are retained. The new prospective V18 motion contract uses adjacent native torso
lengths and a 45-degree hip-to-head direction guard; absolute torso marker errors
are diagnostics. The former 0.18m torso-marker failures stay failed under their
original contracts and are never relabeled. Three ordered phase cycles commit
one set ACK, rather than three separately emitted repetition events. Pending validation must not be reported as a successful task.

This task-local successor reuses the original 2.2m barbell and unchanged505-frame,
30fps,16.8s authored3-repetition resource. At native0.1s it applies169 exact
samples0..504 every3; it does not claim505 executed native frames. Robot supply
and cleanup run beside actual human motion. Block stretch and towel wipe retain
actual native FK/motion/support ACK gates, not timer-only completion.

`layout_candidate_v2.json` is ONE newly authored SOURCE-frame floor candidate,
not an observed layout. Each fixed zone gets one downward ray before placement;
actual stage IDs and one common floor height are recorded. Missing/blocked or
nonplanar points stop. No alternative pose, route, height or furniture search.
Actual numeric root min/max plus reviewed23b map source geometry to BODY once
for initial placement/destinations. FRAME_BOUND/anchor_ready/semantic-grip/force
contact authority remains false. Original strict helpers and failed raw remain.
Robot carry uses retained measured BODY/EE K through the installed native manager,
with actual all-EE ownership and same-ID acquire/update/release. Human deadlift
uses authored bilateral same-ID attachment with per-sample kinematic offsets;
that is explicitly not rigid physical grip or force closure.

Both modes use the same world, layout, controller and240-native-second budget:
`reference` uses the private scripted rule; `qwen` uses only the3current PNGs,
static full grammar and last8own feedback via `PublicSceneQwenClient`. It has48
choices, greedy192 suffix tokens,10-tick WAIT admission, no rule fallback.

ROOT deploys the exact reviewed source closure to
`/home/users/junwoojung/household-state-bench/task_worktrees/exercise-reference-v2`.
Invoke `scripts/run_exercise_reference_v2.py --repo <isolated> --plan <plan>
--plan-sha256 <sha> --parent-control <mode-parent-control> --parent-lock-fd <fd>
--execute` with native3.9. Parent holds the sharedGPU0 OFD across model+worker,
reserves the prospective paired case, waits and records actual exit. No child
launcher, source overwrite, retry or seed reservation runs during CPU authoring.
The plan/preflight binds exact runtime/external13roles, source/layout peer,
23b peer, descriptor2proofs, seed inventory, mode and model endpoint. This code
alone is not an executable plan or launch approval.

Every actual control tick is recorded with3raw views and uncut video. First
runtime failure is preserved, including partial-constructor0tick clip when the
owned native world can be captured. Failure/short clips are not full references.
Still pending: independent source review, fresh paired plan/runtime/parent,
actual layout/FK/native run, decoder/alignment and current terminal audit.

The r2 isolated root is `task_worktrees/exercise-reference-v2-r2`. Its task-local
`InstalledManagersV2` compares complete normalized CodeType contents rather than
marshal's reference/intern encoding. File, module, class, method and globals
identity gates remain. Each actual method records filename, flags, lines/tables,
bytecode, recursively typed constants/names and any differences before refusal.
Old6415 code, the failed105010000case and its raw files remain unchanged.

The r3 isolated root is `task_worktrees/exercise-reference-v2-r3`. The floor
identity gate now reads the strict integer `habitat_sim.stage_id` export from
the already byte-verified loaded SDK, following upstream PARTNR's floor helper.
It records that value and the verified module paths, requires each unchanged
single down-ray to hit that exact ID, and uses the same ID in released-support
checks (including the mat destination). The layout's historical `[-1]` entries
are declarations only. Heights, five XZ points, common-plane tolerance, native
routes, support rays, FK and carry-sweep gates are unchanged. The old r2 failed
case/seed105010010 is preserved; this correction is not native task success.

The r3 plan must explicitly select clock profile
`exercise_requested_0p1_measured_native_elapsed_v3`. Locomotion/control still
requests `.1` seconds, while each step records actual before/after native time.
Wait duration, the native budget and the four-second work phases use actual
native elapsed time. The 169 selected authored deadlift samples retain source
frames `0,3,...,504` and their original timestamps; when the SDK advances less
than `.1`, extra recorded intervals hold the preceding pose until the next
source timestamp is due. A clock jump that skips a selected sample is rejected.
All actual intervals remain in the uncut video. Source16.8 seconds, accumulated
native time, requested control time and video duration are distinct records.

The r4 root is `task_worktrees/exercise-reference-v2-r4`, with explicit floor
profile `exercise_exact_rug_per_zone_floor_v4`. Its plan pins the original house
scene-instance file, exact rug config and category CSV. At unchanged fixed ray
points, only `next_station` may use the exact static template
`6612b8bbaa15f88ff679932eb9b370d843831c75`; the actual native object ID and handle
are checked instead of assuming ID92. All other zones require the SDK stage ID.
The stage-only planes retain their .015m common-plane gate. Each zone's measured
height translates only its initial authored poses in Y: the lift motion remains
on the lift plane, while the next-station mat, props and human pose use the rug
plane. Source X/Z positions, geometry and actual support/FK/carry/route gates are
unchanged. These measurements do not establish contact forces or FRAME_BOUND.

## Root-operated successors and actual work approaches

The current root entry is `scripts/run_exercise_reference_v5.py`. Each immutable
plan binds its isolated source root, exact layout, installed native3.9 API files,
GPU0 UUID and one new seed. An optional `BLOCKING_KERNEL_ONCE` lease performs
one blocking kernel flock call; it does not poll owners or retry a run. The
waiting process creates no environment and reserves no seed before admission.

`layout_v20.json` adds two fixed human work poses. Actual recorded navmesh
readback supplies the towel pose; one downward ray at each exact pose binds its
existing stage/rug support. A blocked point stops without searching alternatives.
The human walks and turns to each prop before beginning work. A selected future
work kind is private: input observations report only actual WALK/TURN until work
begins. The current prop is rechecked after approach before its claim is taken.

R20/R21 stopped at initial bar acquisition. The first R21 diagnosis treated the
small motion as roundoff, but that did not resolve it. Source inspection then
identified a full6D IK solve at lift fraction0 immediately after grasp, before
any upward clearance was requested. The next successor ends that control phase
after grasp and starts lifting on the next actual native interval. The original
upward-only source-contact gate is restored; no downward-contact allowance is
retained. R20/R21 failures and their consumed seeds remain unchanged.

R22 passed the initial grasp/lift and actual towel reach/face-wipe poses, then
stopped during bar placement: linear interpolation of arm joints pitched one
bar end through the floor midway to a reachable endpoint. The next prospective
controller aligns the held bar0.30m above the unchanged destination for0.8s,
then lowers vertically for0.8s, fitting the actual full6D hand pose each interval.
That path uses tighter0.2mm/0.0002-Frobenius FK acceptance. The final vertical
landing alone may touch the exact declared destination support within3mm of its
measured floor; lateral travel, other surfaces and deeper penetration remain
blocked. Every such landing contact is counted separately in the sweep log.
This is an explicit Place-contact contract, not proof of contact forces or a
continuous swept volume. No native successful complete reference is claimed yet.

R24's actual Cartesian lowering reached micrometre hand residuals, but the due
0.8s native phase evaluated just below1.0 after floating subtraction. That
incorrectly disabled its declared final support-contact branch. The next source
uses a1ns clock comparison before clamping a due phase to1.0; geometric contact,
FK and destination tolerances are unchanged. Its failed32.696s recording stays
failed, and the full raw PNGs remain preserved on the server.

R25 completed all three human works and returned barbell/block. The last towel
acquisition produced a measured native attachment within the existing native
1e-5 rigidity contract, then the authored-transform1e-6 inverse rejected that
same accepted offset. The successor uses the existing measured-native inverse
for measured attachment K at all three hand-target conversions. It retains raw
measurements and the original native1e-5 and authored1e-6 contracts; no projection,
normalization, asset scaling, reflection or destination edit is introduced.

R26 reached the last towel carry, where the accepted native float offset still
carried enough roundoff to cross the existing rigidity bound after composition.
The next source retains and checks every raw observation. After the original
native1e-5 gate accepts a measured offset, it constructs a separate proper SO3
manager command with≤1e-5 elementwise change and verifies≤1e-5 actual application
change. Mesh geometry and raw measured matrices are untouched. Every later held
measurement is archived before the held-relative gate. This command construction
passed the real native3.9 CPU fixture without Env/Simulator/model creation.

R27 identified an upstream origin: after the human's towel work, the object's
raw body was already outside the same native rigidity bound before robot snap.
The human held-object path now constructs one complete rigid pose command from
the current hand and authored orientation each interval, replacing separate
rotation/translation setters that retained prior transform roundoff. Incoming
raw matrices are checked before the command, and raw readbacks afterward retain
the same1e-5 gate. Full raw actor/object/grasp state is saved on a failure before
any cleanup. The native3.9 CPU fixture checks the command's unit rotation and
unchanged hand anchor; full reference execution remains a separate gate.
