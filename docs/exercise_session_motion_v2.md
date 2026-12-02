# Four-exercise session motion profile V2

This is an opt-in authored motion profile, not a replacement of historical
recordings or a claim that the new motions already pass Habitat rendering.
The old motion source and old fitters remain unchanged. Native key-pose,
continuous-motion, grasp/release and visual qualification are still required.

## Why the earlier torso could turn

The old `NativeDeadliftRetarget.fit` objective contains feet, knees,
`spine3/neck/head` centreline points and two end-effector targets. It does not
contain the left/right collar/shoulder span, elbow bend plane or a chest-facing
orientation marker. Its hip-to-head 45-degree guard cannot detect a chest
rotating around that same axis. Quaternion `q/-q` sign continuity also does not
bound actual axial rotation.

The new CPU witness keeps every torso centreline cosine exactly 1.0 while
rotating the shoulder span by 90 degrees. The old centreline guard still
accepts; the new transverse guard rejects. This demonstrates an objective/gate
blind spot. It is not an independent replay or exact causal proof of every
twist visible in an earlier native video.

V2 adds named collar/shoulder positions, elbow bend targets and a calibrated
native chest and head forward/right markers to the FK objective. A work bout freezes the
intended forward and transverse frame. It measures the raw fitted shoulder
axis instead of redefining the target from that fitted pose. New gates are
12 degrees of transverse shoulder twist, 12 degrees of raw head forward/right
angular error, 5.5 cm collar/shoulder residual and
8 cm elbow residual. Original hand, foot-anchor and sole gates are retained.
No raw native rotation is projected, no avatar or prop is resized, and no
solver threshold is loosened. A rejected sample remains a rejected sample.

## Integration API

`NativeSessionRetargetV2` accepts the same constructor as
`NativeDeadliftRetarget`. The existing `.fit(source_index, strict=...)` API
uses the unchanged 505-frame/16.8-second/three-repetition deadlift resource.
The 169 native control samples and the held floor pauses are unchanged.

For the other movements:

```python
sample = sample_authored_work(
    "ArmCurl", elapsed_native_work_seconds,
    dict(pose.initial, pelvis=pose.pelvis0), pose.initial_hands,
    forward=pose.work_forward, duration=12.0,
)
row = pose.fit_targets(
    sample["hands_world"], pelvis_drop=sample["pelvis_drop"],
    torso_pitch=sample["torso_pitch"],
    head_offset=sample["head_offset_world"],
    elbow_targets=sample["elbows_world"], strict=False, label="ArmCurl",
)
```

`fit_authored_work(work, elapsed, duration=..., strict=...)` wraps that sequence.
Hands and offsets are world coordinates; angles are radians. The frame uses
horizontal intended forward, world +Y and anatomical right. CPU tests check
yaw/translation equivariance. Native imports are lazy; no new dependency,
simulator, process, download, model or GPU starts at import.

| Work | Authored qualified motion | Default time |
| --- | --- | ---: |
| `DeadliftSet` | Existing 3-repetition bar trajectory; new transverse fit | 16.8 s |
| `ArmCurl` | 3 left-arm curls; elbow beside torso, other hand resting | 12 s |
| `GobletSquat` | 3 goblet squats; both hands retain the handle, pelvis lowers 24 cm | 12 s |
| `YogaSequence` | Mountain, upward salute, chair, gentle forward fold, recovery | 14 s |
| `TowelWipe` | Held towel follows a lateral forehead path | 4 s |
| `DrinkWater` | Open sport bottle approaches mouth and tilts up to 55 degrees | 4 s |
| `Rest` | Upright between-exercise pause with small authored breathing-like excursion | 4 s |

The sample describes qualified work, not pickup or completion. The adapter
must animate reach, actual same-ID grasp, preparation into the first pose,
lower/release and recovery. `qualified_work_finished` is never a native ACK.
It must not commit work before the required real sampled poses and ownership
boundaries pass. `ArmCurlSet` and `GobletSquatSet` are compatibility aliases;
the canonical workflow IDs are `ArmCurl` and `GobletSquat`.

The open bottle's body is Y-up with mouth at 0.26 m and grip centre at 0.12 m.
The target uses that 14 cm grip-to-mouth span. The person's mouth target is an
authoring anchor relative to the admitted initial upright head and known
facing, not a measured semantic mouth landmark. Actual rendered head/bottle
rim alignment must still be measured and reviewed by the native adapter.
Liquid, swallowing and cap
operation are not simulated. Yoga uses the already-flat mat: no rigid
rolled/flat model swap is an unrolling animation. None of these new target
profiles is a retargeted CMU clip or a validated exercise-technique claim.

## Between-repetition rests and early cleanup

All normal curl/squat samples retain the use lease, including the lowest
between-repetition pose and the final target pending physical completion.
The first and second repetition boundaries (4 and 8 seconds with the 12-second
profile) expose `rest_boundary_candidate`. That flag does not release anything.

A separately implemented adapter may pause qualified work at 4 seconds,
actually lower/release the same dumbbell onto its ready support, keep the
exercise-session use lease, stand/rest for 2 seconds at the exercise station,
regrasp that same ID and resume at qualified time 4.1 seconds. This supplies
a visible empty-hand break without treating release alone as finished work.
The actual transfer/release/resume still requires native validation; this
motion source does not synthesize those ACKs or suppress robot action outputs.

## Evidence and remaining gates

[CPU contract evidence](evidence/exercise_session_motion_v2/cpu_motion_contract.json)
records nine prior passing boundaries plus two additional head-facing CPU
boundaries and the source hashes. The unchanged nine were not rerun for the
head extension. Tests cover the old
centreline yaw blind spot, fixed-frame forward bending, three visible curl
cycles, held squat boundaries, distinct yoga key poses, open-bottle geometry,
continuity and scene-frame equivariance. Seven old CMU resources were not
retargeted or replayed for these checks.

ROOT must still inspect actual shoulders, elbows, wrist/palm/tool alignment,
feet and the complete same-ID trajectory. End-effector accuracy alone does
not establish a natural hand grasp, collision safety, force-bearing contact,
exercise biomechanics, full-task success or model performance.
