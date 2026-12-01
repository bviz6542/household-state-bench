# Dinner V8 human motion profile: natural_v9

This opt-in authoring profile keeps the V8 dinner goal, five ingredients, shared serving/cleanup capabilities and the same native objects. It changes presentation/skill execution, not Qwen or a learned policy. It has no model calls or training. `legacy` remains the replay default.

**Current result:** one complete reference now succeeds with natural preparation
and the explicitly selected legacy serving profile:533.896 native seconds and
a537-second uncut movie. See the [complete execution and limits](dinner_human_motion_v9_full_reference.md).

The motion pipeline reuses Habitat reach data and the existing standing reach/interpolation helpers. For bimanual work, the full left/right SDK body samples are blended before independent arm fitting. A left-hand body offset by itself had put the other hand beyond the actual arm length. The new arm fit keeps a calibrated elbow hinge and pole, limits wrist twist, and reads anatomical wrist links separately from configured EEs. Finger presets are absolute and bounded, with a measured MCP grip and URDF-directed thumb opposition. These are authored kinematics, not skin contact or force simulation.

Human transport uses reach → verified same-object grasp → lift → actual travel → lower → verified release → retract. Knife and ladle work have the same explicit pickup and return phases. No work time is credited during those transitions. Full qualified work is latched while the completed tool is returned, but current support, empty-hand and same-object checks remain required for the final commit. The static wash also has a timed entry and return.

## Native authoring evidence (in progress)

The bounded `--setup-only --motion-showcase` renders are staged operator QA, with explicit initial actor/object placements. They are not full task episodes, model trials, or model inputs. Raw videos and failed attempts are preserved under Pro6000 `outputs/dinner_v9_motion_probe*` and local `build/dinner-reference/v9-motion`.

- Probe01/02: right-arm reach errors remained about13–22cm; small endpoint error/anatomy was not claimed. SDK request compensation alone did not solve the misplaced shared torso.
- Probe03: balanced body gave actual wash hand errors19/16mm and stir4.5/1.1mm, with the stir geometry gate true. The knife hand fitted but blade edge error87.8mm failed its physical gate; the old fixed tool-in-wrist rotation needed calibration. Portion and standalone pickup still failed.
- Probe04–06: pickup/return transition errors were retained. Reach duration now adapts to actual FK displacement and the lifted pose keeps the same body/root. Pickup/place and wash were rendered; some tool paths still failed the unchanged12cm-per-sample guard.
- Probe07–08: all64 stir work frames passed the physical and arm checks. Probe08 also passed42/42 chop frames, after calibration included the actual blade edge rather than the wrist alone. These are geometry checks, not a judgment that every grip looks natural. Independent visual review still found overlapping chop hands and a wash pose that supported the food from underneath.
- Probe08–11: soup portioning remained unqualified: failed pours or a discontinuous tool path were preserved. The new path uses8 seconds per scoop/pour cycle, two cycles per bowl, and73 key poses. The anatomical caps were not relaxed to make it pass.
- Probe12 rendered655 frames/65.5 seconds, including all five staged motions; its owned Env closed. Chop passed42/42 and stir64/64 measured work frames. Portion passed only60/161 frames and recorded zero scoops/pours, so the whole profile did not qualify. The65.5-second right-camera preview preserves every time frame and is staged engineering QA, not a complete dinner task.
- Actual wash images revealed a separate rim problem despite its final arm/hand checks: the left forearm crossed the counter plane and the wrist/palm were hidden below the rim. The small measured forearm rotations did not support blaming a large wrist/elbow twist. The next correction raises the food from rim−6cm to rim−2cm and checks named elbow/wrist clearance while leaving palm contacts inside the basin.
- The portion failure included physically unreachable wrist goals. A relative70-degree pour was added to an already tilted cup, producing a target around91 degrees in this case. The next authored path caps the *world* cup tilt at65 degrees and requires a separate natural-profile native stance calibration. An old legacy stance is insufficient for a full natural-profile run. Those corrections are CPU-checked only until a fresh native run verifies them.

## Preparation probe13: actual revised motions

Pro6000 GPU0 seed104730013 rendered354 frames/35.4 seconds for the four explicitly requested preparation stages: pickup/place, wash, chop and stir. Its owned Env closed and no other process was signalled. This is a staged motion check with zero task trials, model calls or training; soup portioning was not requested in this run.

The wash contains five entry samples and25 valid work samples. At its final work sample, the minimum named elbow/wrist center clearance was23.05mm above the counter plane; both measured palm contacts remained about22mm below it. Chop passed42/42 and stir64/64 physical/arm work samples. The explicit `tool_cylinder` grip closes the right fingers further around a revised proximal-finger grip point, while food grips retain their earlier parameters. The left chop stabilizer is also farther from the blade path.

Root and a separate assistant inspected11 actual wash/chop/stir frames. The grips and separate hand roles are clearer, without an obvious reversed elbow in those images. The wash still crouches deeply and has some occlusion; the stirring left hand remains flat. These qualitative inspections are not human-subject ratings, skin/handle contact certification, or a full collision audit. The next remaining runtime check is the new portion geometry/stance calibration, followed by a complete natural-profile dinner rollout.

The subsequent natural-portion calibration14 rejected all12 public candidates for the first bowl at the necessary reach check; it produced no timed work or stance plan. That experimental rewrite remains unqualified. The complete preparation revision can instead explicitly retain existing V8 serving geometry with `--portion-motion-profile legacy`, while still wrapping tool pickup and return in timed native reach motions. This mixed configuration is recorded in the execution freeze and result. It must pass its own native connection check; an old full video alone does not validate the new combination.

The experimental all-natural serving path remains unqualified. A complete
mixed-profile reference is now available, as linked above. Full anatomy,
contact/collision and additional human policies remain separate validation work.

## Whole-scenario connection checks

The explicitly mixed preparation/legacy-serving showcase17 completed240 frames/24 seconds with121/121 physically qualified serving samples, two scoops, two pours and an animated tool return. This verifies that connection, not natural-anatomy quality for legacy serving.

Complete connection attempts101–103 were stopped by native guards and their failed seeds remain consumed. Attempt102 exposed an SDK detail: setting humanoid yaw alone can move its derived ground point when a mocap offset is present. Facing now reapplies the authoritative ground position, as walking already does; the existing2mm root guard remains unchanged. Attempt103 then completed tomato transport and spoon pickup, but failed spoon placement: the route used the dining station centre while the actual off-centre wrist goal was about1.05m away horizontally. The28.1mm endpoint error exceeded the unchanged25mm limit.

Destination routing uses the final object placement position and measured native hand/object transform. At most12 real navmesh endpoints are tested without advancing physics. Each candidate predicts the rotating grip from its stopped carry pose, checks the existing reach endpoint, and restores the actor, object and native grasp state. The selected path must still be walked; the actual placement motion retains its speed, release and support checks. Eight focused CPU integration tests passed at this stage; later connection results follow below.

Actual frames200/310 from attempt103 also exposed a separate posture problem: bending to reach the low spoon shelf was retained during walking. `dinner_carry_recovery_v9.py` adds a timed transition to the full SDK standing body before walking, including departures that already hold a washed/chopped ingredient. The selected arm reaches a fixed comfortable carry point while the standing spine, feet and opposite arm stay fixed. The actual object ID and calibrated native grasp stay with the caller. Both-hand speed, native clock and root checks remain active. Cabinet/counter clearance still requires native video inspection.

Queued attempt104 was cancelled **before** acquiring GPU0, claiming a seed or creating an environment, so this posture issue could be included before rendering another complete video. The cancellation receipt distinguishes that zero-native attempt from the failed consumed seeds101–103. Future source-admission parents can pass their shared kernel lock descriptor using `--gpu0-lock-fd`, retaining the same lease through child environment closure and avoiding a release/reacquire gap.

Attempt105 confirmed actual spoon delivery with the new upright recovery, followed by tomato_b washing, chopping, insertion and stirring. Potato washing then received zero work credit from nominal180.7 seconds through495 seconds. The operator stopped only this owned native process; environment closure and lease release were confirmed. This is an incomplete engineering run, with no model/training calls. The next check isolates all five wash materials with the same size-dependent hand separation as the full runner, retaining invalid anatomy/contact/rim audits. Active washing geometry that remains invalid for more than three native seconds now produces a diagnostic and stops, rather than recording minutes of uncredited motion. Targets and validity thresholds are unchanged.

The five-material probe18 completed85 frames and55/55 valid work samples, with measured minimum elbow/wrist heights35–39mm above the rim. Those explicitly placed fixtures are not evidence that every full navigation arrival is feasible. Their setup assigned ground position before SDK yaw, so the next comparison reanchors the actual ground point after yaw and checks it against the real navmesh. It compares only three declared food-target shifts toward the basin front (0/5/10cm), keeping hand-size formulas and validity limits. A proposal is emitted only when all five materials pass11/11 samples at measured navigable placements; the complete reference must still walk there and pass its own execution checks.

Probe19 completed all15 fixtures/255 frames and closed its environment. Both0cm and5cm conditions qualified all five materials;10cm qualified one. The selected smallest offset is therefore0cm: the food target stays unchanged. Its measured stance is(-11.812916,0.177589,-1.330000), heading−3.085793 radians. The complete runner now loads that operator proposal, checks the current sink/navmesh, walks to its exact stance and matches its measured heading. Its held handoff and washing share the qualified work centre and per-material hand spacing. Post-wash surface placement remains separate. Natural transport also computes the resting height from rotated collision bounds, so rotating a payload does not silently reuse its unrotated height. Actual full-reference validation remains required.

Attempt106 reached the qualified site but its newly added one-microradian facing condition did not terminate. The stopped actual heading differed by0.000837 radians (0.048 degrees), with0.85mm accumulated ground drift after repeated SDK stop/reapply calls. The operator closed that run before washing. Placement/legacy-serving turns now use a physical1mrad direction budget (at most1mm at the1m facing reference), record the actual heading residual and stop with a diagnostic if facing exceeds five native seconds. Existing2mm root,25mm reach,12mm palm and work/rim/support checks remain active. This changes controller termination, without granting work or task credit.

Attempt107 completed the five walked wash connections, five chop/add/stir stages
and final cooking motion. It stopped before the first bowl at the paused legacy
serving planner: restoring its derived SDK base left a0.187583mm residual, while
offset, joints, objects, grasp and clock were unchanged. The owned environment
closed; its4599-frame/459.9-second movie is a preserved incomplete engineering
run, not a task or model success.

The planner now snapshots the actual articulated object's world matrix. After
the provisional SDK pose returns, it first checks the existing2mm root envelope
and unchanged offset/joints/objects/grasp/clock, then restores that original raw
matrix and updates the actor. Both raw and derived roots must still meet the
original1e-6 final check. Five focused CPU regression tests cover the measured
residual, larger changes, state loss and failed post-update restoration. The next
complete native run must verify this correction; no new success is implied here.

Attempt108 also completed preparation, but the explicit raw-matrix setter left
a0.169725mm raw/derived residual and the new1e-6 planner check stopped serving.
It closed without a completed task. A separate renderer-free native API probe20
tested eight ordinary rotations on the same articulated asset; both matrix and
rotation/translation setters returned within2.4e-7. That probe did not reproduce
the task-state residual and does not establish its internal cause.

The paused facing planner now uses the **existing transport/tool root envelope**:
maximum matrix-element change0.002 and three-dimensional translation change2mm,
measured separately for the raw and derived roots. It retains the observed
residual rather than repeatedly correcting it or claiming exact restoration.
Offsets, joints and object transforms remain within1e-6; identity/grasp are
unchanged and no native time is advanced. All subsequent hand/endpoint, speed,
rim, tool immersion and qualified-work gates remain unchanged and remeasure the
actual state. This relaxes the newly authored paused-planning consistency check,
not the existing manipulation or work criteria. A short serving connection must
pass before another complete rollout.

Serving connection21 passed121 positive physical samples, two scoops/pours and
the animated return. Attempt109 then completed all preparation, both filled
bowls, both cleanup transports and the robot's first bowl delivery. The human
picked up the second bowl but could not reach its fixed far-table slot: the
closest tested navigable stance was1.379m away and the hand fit missed by337mm.
This is a placement-skill failure, not a failed cooking motion or model trial.

Revised bowl placement uses the unchanged goal region, **on the dining table**,
instead of requiring that unreachable fixed coordinate. Both actors use the
same bounded free-slot candidates from the actual tabletop bounds, current
payload footprint, placed items and other active transport reservations. The
human must still pass its native route and25mm reach checks. The chosen point
is frozen for that transport, and the actual released footprint, empty hand and
native table support are checked without correcting a human-released object.
The seven setting positions and actor permissions remain unchanged. A separate
staged two-bowl pickup/place probe precedes the next full run; its explicit actor
setup is not evidence of walking or whole-task success.

Staged placement22 stopped after the first actual lower/release. Native table
support was true, but its20.25mm position residual and changed wrist rotation
made the released footprint fail the unchanged12mm clearance check. Therefore
the conditional full110 never launched. Planning now encloses all rotations
about the payload origin and uses40mm clearance, reserving25mm translation
padding for other active destinations. The final check still uses the actual
released geometry and12mm clearance; it does not move the released bowl or
accept the planned footprint as observed evidence. This is conservative skill
planning, with success still conditional on a fresh native two-bowl check.

Placement23 found zero candidates before lowering either bowl, so full111 also
did not launch. Its recorded geometry exposed a sampling gap: the grid spanned
the whole tabletop and skipped the narrow usable edge strips after subtracting
payload size and clearance. With identical recorded geometry and margins, a
CPU check found14 valid edge centres. The grid now spans the feasible **object
centre** intervals, retaining the same hull, occupancy and clearance checks.
The next two-bowl native probe must still establish actual placement success.
