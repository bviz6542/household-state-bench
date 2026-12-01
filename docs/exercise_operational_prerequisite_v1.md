# One-barbell operational prerequisite

This is a **new component-only worker**, not the existing exercise reference.
There is no supplied or validated layout, runtime, fresh seed or frozen plan.
No native execution is authorized by the code or its CPU tests.

The retained resources are the original 2.2 m barbell, block, mat and towel, and
the unchanged 505-frame/30 fps/16.8 s, three-repetition authored motion. Only the
barbell is an operational target. The other three remain present at the single
reviewed initial layout and are checked for unintended ID/pose changes.

The intended one-attempt sequence is:

1. Observe original templates with the unchanged installed-class descriptor
   checks. A provisional bounds candidate may define an initial static placement
   and experimental body-space grip hypothesis. Raw observations are retained.
   It does not produce `frame_verified`, `FRAME_BOUND` or a `bound_anchor`.
2. Fit native human anatomy at source frames 0, 78, 132, 186, 432 and 504 without
   advancing time. Save three actual views per pose. Restore human joints,
   offset/base/native root and bar body numerically before the operation. These
   six fits do not perform a human grasp, three repetitions or continuous motion.
3. Walk the human to the declared next location and observe its actual native
   body root outside the existing lift region plus margin. Record all actual
   time and views. No cached position label can independently pass departure.
4. Move the robot to the one declared source approach, fit its arm within actual
   scalar limits, and interpolate the actual reach over eight native ticks.
5. Acquire the exact same bar ID with `snap_to_obj(force=False)`. Read raw body,
   EE and all grasp-manager slots before/after snap. Set only this manager's
   private `_keep_T = inverse(actual_EE) @ actual_BODY`, then invoke the installed
   `update_object_to_grasp`. Reject excessive jump or grip residual without an
   object-pose undo. A post-snap exception cleans up this intended held ID before
   any step, render or identity-offset fallback update.
6. Keep the measured BODY offset unchanged through the fixed route and bounded
   actor yaw/arm control. Only the native manager writes the carried object's
   transform. A goal BODY pose implies `goal_EE = goal_BODY @ inverse(K)`.
   Unsupported non-yaw alignment or an unmet final position/orientation fails.
7. Desnap once, verify every relevant manager/EE slot is empty, clear only the
   released manager's stale private offset, and check current target support,
   pose and drift for 20 more actual steps. No object setter runs after release.

The source binds the installed GraspManager, ArticulatedAgentManager/Data and
KinematicRelationshipManager/Graph classes and selected compiled methods to the
exact copied source contracts. It enumerates the complete `grasp_mgrs` lists,
checking configured counts and each actual simulator/actor/EE index. The first
manager convenience property is insufficient. It records only the bar's current
immediate KRM relationships and refuses registered children; it neither resets
the graph nor claims to prove every relationship in the house.

The original per-component budgets remain explicit in `BUDGET`: 600 total
native steps at 0.1 s, 150 departure steps, 400 transfer steps including reaches,
and 20 released observations. Actual FK probes are separately recorded and may
not move the held bar. Every native tick records body/EE/K, all ownership slots,
bar relationships, other props and both native actor roots/joints. The continuous
three-view movie covers operational ticks; static zero-time views are separate.

The long-bar check retains the existing eight-subinterval, eight-box-corner and
17-shaft-point ray sampling. It uses measured root/body frames. It is not a
continuous collision sweep or force-contact proof. The installed manager's
kinematic update is itself an EE-driven object-transform assignment; placing it
inside SDK code does not create force closure, real dual-hand contact, balance,
20 kg strength or gravity-stable released support.

The worker requires independent source/candidate/layout reviews, exact source
and external data/API files, preserved descriptor evidence, fresh parent/global
and task seed ledgers, the inherited shared GPU0 lock and a task-local lock.
It has no freeze, watcher, retry, alternate pose/height/route or model path.
The parent and final frozen-plan reviews are separate work and do not yet exist.

Nine CPU tests use explicitly synthetic matrices/managers, including the second
human EE, BODY versus unrelated root, native-only update, retained acquisition
jump, post-snap exception cleanup, stale/retuned offsets, foreign markers,
registered children and DRAFT refusal. They do not construct a world, bind real
SDK classes, execute the complete scheduler/recorder, fit the old motion or
validate a layout. Those actual paths remain pending independent review and
native evidence. All result paths retain `native_ready=False`, no workflow
commits and no frame/semantic-grip authority.

Rejected static fits now preserve the failed retarget history and directly read
hands/feet/body/joints/bar/clock in a flushed, fsynced file before restoration.
Secondary recording errors do not replace the fit exception. Stored joint
packets use float copies while original native restore values remain unchanged.
Constructor-attempt counts and initializer audit are retained even when a partial
failure occurs before the world receives an owned Env attribute; an attempt is
not a completed initialization. Three successor CPU regressions cover these
evidence boundaries without rerunning the original nine tests.
