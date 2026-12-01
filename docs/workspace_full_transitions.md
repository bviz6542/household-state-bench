# Workspace entry, work, exit and resume — CPU source only

The new `WorkspaceTransitionWorld` is a distinct, unlaunched full driver. The
existing `root_heading_once_v1` setup-only CLI and `WorkspaceWorld.run` guard
remain unchanged. There is no new launcher, frozen plan, runtime, layout or seed.
The current fixed-front prerequisite has one passing point and four failures;
its 4cm snap gate, points, radius, device orientation, hand targets and thresholds
are preserved. This implementation cannot make that prerequisite pass.

The driver keeps the existing goal: prepare the same laptop, move the laptop,
keyboard and mouse from the shared desk to the dedicated desk, perform the five
ACK-gated human work stages and put the cable in its assigned storage area.
Human available-work priorities stay private. Both actors may perform useful
transport. No unique next-help answer, new action, reward or task is introduced.

`workspace_transitions.py` supplies one fixed absolute F/q path and a synchronous
item interaction lease. The lease and persistent human job are admitted together
before approach and survive PLAN, ENTER, WORK, EXIT and RESUME_BARRIER. Existing
claims, held objects, admitted pending commands and every same-item transport job
(including released/retracting jobs) prevent conflicting admission. Robot jobs
already accepted are never canceled. Unrelated robot transport continues. The
public grammar remains complete; leased-item choices get current BUSY feedback.

The one unchanged endpoint solver produces an absolute target. It is not a yaw
delta replayed on the visible stance. Proper rigid root rotation uses shortest
arc SLERP, with native quaternion joint offsets/counts. B/O are paired through
`O = C inverse(B) F`. The fixed ground anchor and C must be preserved. Changed
unsupported joints are refused; this binding does not guess scalar units/limits.

N is computed once as specified by the reviewed v2 design, minimum 8 and maximum
80. N-1 intervals move; the last real interval is the entry-settle/exit-resume
barrier. N+1 planned states include alpha0, at most 81. One failed adjacent FK
sample stops the path: there is no subdivision, N increase, second endpoint fit,
alternative stance or angle search. The endpoint still calls the same single
48-iteration-per-hand final FK refinement. Its internal operations are counted
separately from the 81 path samples.

`workspace_transition_state.py` inventories the already existing human
controllers by actual identity and records their owner aliases. It preserves
typed fields, joint-pose cache aliases, gait index, prior orientation, motion
buffer digests, native F/B/O/C/q/base, held IDs, fixed-arm owner, awake state,
available velocities and actual sensor matrices/owners. Planning is paused and
cannot admit, step, commit, grasp or export a normal policy frame. Original
native pose values and typed controller references are restored in finally,
then read back with 1e-5 numeric tolerance and exact key/ID/container/cache rules.
Unknown fields or changed immutable buffers fail closed. This is an explicit
checked inventory, not an opaque whole-Simulator snapshot or exact-resume claim.
The retained ENTRY snapshot has one private typed job slot: the fingerprint
checks its exact class, world and human-job identity, unchanged item/work kind,
and creation-time native-target identity/digest. Every ordinary job field is
still fingerprinted. The generic serializer does not accept PlanningSnapshot
or other opaque values and never follows a snapshot back into its world. This
allows the WORK-ACKed job to enter an EXIT transaction without weakening
ownership, semantic mutation detection or restore checks.
The pure workflow has its own exact eight-field inventory. Its explicit
`snapshot()` sorts `completed_work` while retaining native IDs, claims, work and
time; policy, durations and full event history are fingerprinted alongside it.
Unknown workflow fields fail closed. The generic serializer still rejects sets
and opaque objects. A simplified earlier CPU flow double had missed this real
workflow set; the failed successor boundary and its source bytes are preserved.

The monotonic planning clock includes the snapshot inventory, endpoint and one
path. Cooperative checks enforce 60 seconds and a separate 10-second restoration
grace; scoped Python operation-edge checks cover the pinned endpoint callgraph.
A blocking SDK call can defeat a cooperative check, so a new independently
reviewed owning-parent heartbeat watchdog is mandatory before construction.
The current wait-only parent does not meet that gate. A timeout cannot ACK work.

All actual entry, work, exit, settle/resume and subsequent gait intervals count
toward the unchanged 180 native seconds. The measured actual clock drives time;
the 0.1-second request and bounded 0.20000001 interval upper limit are distinct.
Entry reserves original work duration plus worst-case exit; work/commit and exit
have their own current remaining-time checks. The last entry interval is never
credited as work. A genuine work ACK survives an exit failure, while its physical
lease/job stays active and the reference remains incomplete. Cleanup never
teleports a failed transition back to a successful state.

Every actual human interval records F/q/hands/feet, phase and lease, without the
old 12-sample cap. Actual post-step transition poses are compared with the single
planned FK path. Original facing .2/.8/upright .95 and reach .12m gates hold at
work start and each work interval. Wrist-cycle, nonstatic native joint/link ACK,
same-ID transport, fixed camera policy, three raw same-tick images, static prompt
and viewer/private-output separation are reused. No shared visualization source
changes are part of this work.

Contact, foot planting, meaningful unexposed anatomical limits, force, gaze and
whole-pose collision certification remain **UNVALIDATED**. Large measured
continuity errors and the unchanged endpoint/geometry gates still fail. A CPU
test, source review or a timer is not proof of full Habitat execution. The nine
new CPU tests cover absolute interpolation, hard bounds, lease/retract conflicts,
real terminal semantics, wall/native reserves, typed restore/cache mutation and
the work-ACK boundary and cleanup despite diagnostic I/O failure. Actual full Habitat reference, video and terminal audit
remain pending, with native readiness false.

The [source evidence packet](evidence/workspace_full_transition_source_v1/)
retains both the original finding and limited successor review. These CPU
results are not an actual entry/exit or full native reference run.
