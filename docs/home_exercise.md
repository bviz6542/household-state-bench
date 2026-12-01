# Home exercise reference — 바벨 운동과 다음 기구 준비

This task keeps the previously approved **2.2m barbell** and its original
505-frame,30fps,16.8-second,three-repetition positional reference. It is authored
kinematic animation, not captured mocap. Native retargeting preserves that time
axis and measured body/hand/foot deviations on the actual humanoid; it does not
copy21XYZ markers into native quaternion slots or resize anatomy/equipment.

The implemented CPU contract and explicit native driver are new. **R19 validated
all169 declared native samples, both robot supplies and actual BlockStretch.
R20 also reached actual bar recovery, then stopped at initial source-floor sweep
roundoff. TowelWipe and complete cleanup remain unvalidated.** `native_ready`
remains false. CPU tests and successful
references from other tasks do not supply that missing evidence.

The current root-operated entry point and measured ground/frame corrections are
documented in [exercise_reference_v2.md](exercise_reference_v2.md). Older launch
interfaces below are retained as development history.

The current prospective v1.1 motion contract retains the original bar path/time,
actual same-ID hand alignment and foot/support checks. Torso targets use native
adjacent landmark lengths; hip-to-head direction is checked within 45 degrees.
Absolute torso-marker offsets are recorded as diagnostics. Earlier failures stay
failed under their original 0.18m marker contract. R19/R20 executed the V18
contract; these partial executions do not establish a complete reference.

## Intended flow

1. The human actually approaches the released bar at `lift_zone`, bends, grasps,
   performs all three lift/hold/lower/floor-pause cycles, then releases the same
   bar and stands. A lowered pause stays owned by the human.
2. Meanwhile the robot can bring `yoga_block` or `hand_towel` to `next_station`,
   or wait. A flat `yoga_mat` is already laid out; unrolling is not simulated.
3. After the human's final release/support acknowledgement **and actual departure
   outside the lift region**, the robot may retrieve the bar. Release alone is
   insufficient. Source frame76acquisition and434release occur between10Hz
   samples: the driver explicitly uses source0..504every3,169samples, covering
   the unchanged16.8seconds. The first sampled held/unheld transitions are
   recorded at their actual control ticks;505applied native poses are not claimed.
4. The human performs an authored block-supported stretch and a visible towel
   wipe. Their private priorities may differ. If another useful prop is already
   available it is used; a preferred missing item does not force idle. The third
   policy chooses by actual current human-to-prop distance, with work ID ties.
   An unclaimed missing prop can be fetched with actual human transport.
5. Used equipment is returned: barbell and block to `equipment_storage`, used
   towel to `used_towel_home`. An unused towel return goes to `linen_home` and
   cannot complete wiping. All three work commits, current released supports,
   both empty hands and no pending work/claims/jobs are required at termination.

There may be several valid useful supplies or returns. Offline helpful-action
sets and private policy priorities are not policy inputs. No training, reward,
SFT/RL improvement, real human behavior or optimal scheduling is claimed.

## Resources and current boundaries

[`assets/home_exercise_v1.json`](../assets/home_exercise_v1.json) pins the unchanged
barbell/block/flat-mat payloads and reuses the existing attributed rigid towel.
The original motion NPZ and manifest are preserved. Barbell/block/mat procedural
geometry and the towel's CC-BY4.0 terms are separately recorded; a geometry CC0
declaration does not relicense the authored motion. Its original project-authored
internal-use provenance is retained. No URDF, old CMU clips or old media is
republished here.

Native templates are loaded unchanged, including scale/front/up/COM/collision
settings. Render-node transforms calibrate mesh-to-body mapping. The actual bar
bounds must match its retained raw geometry. If node frames differ, import bounds
disagree, a target is unreachable or support fails, the run stops and retains the
failure. No alternate height, asset, seed, pose or surface is searched.

The native driver uses same-ID **force-grasp** and kinematic attachment. Two fitted
hands on the bar are visual/FK constraints, not two independently simulated
force-bearing contacts. A20kg source mass is a placeholder, not measured strength.
The stretch and rigid towel wipe are authored gestures; no tissue/contact force,
cloth deformation, sweat absorption, balance or physiological effect is modeled.

## Explicit native prerequisites and execution

`exercise_native_world.validate_layout()` requires a separately reviewed operator
JSON with these exact fields:

| Field | Meaning |
|---|---|
| `scene_transform_rows` | Rigid row-major4×4 authored-motion→known-house transform; no scaling/reflection |
| `floor_y` | Measured floor height |
| `actor_starts`, `human_lift`, `human_next` | Exact native ground positions and yaws |
| `object_initials` | Exact body-frame pose for all four retained assets |
| `destinations` | Exact object poses by source/staging/final zone |
| `robot_approaches` | Exact navmesh approach per public zone; no route-goal search |
| `support_ids` | Observed allowed native support IDs for each zone |
| `lift_region_xz` | Reserved exercise region, including departure safety margin |
| `grip_anchors_mesh` | Reviewed source-mesh anchors for three movable props |
| `overhead` | Frozen bird-eye camera eye/target |

Also set `schema_version:1` and `scene_id:"102817140"`. Numeric test fixtures are
synthetic validation inputs, **not** a proposed successful house layout. Actual
placement/support, tool readability, humanoid work poses and navigation still
need authoring. Five accepted downward rays out of nine establish the declared
new exercise support contract; the upstream `on` predicate is not modified.

`scripts/run_exercise_reference.py --freeze-plan ...` only makes a CPU candidate
plan, hashing task/shared code, tests, assets, scenario, layout, native URDF,
base motion PKL and source house scaffold. It never takes a GPU lock or imports
Habitat. ROOT must inspect the plan and independent review before execution.

An actual run requires `--plan`, exact `--plan-sha256` and an independent
`--cpu-review` whose `status` is `PASS` and whose `source_sha256` maps every pinned
Python path to its exact digest. A nonblocking kernel flock at
`outputs/operator_records/pro6000_gpu0.lock` protects the whole native lifetime.
The entry point checks the exact Pro6000GPU0UUID,4GiBfree memory, native interpreter
binding and absence of Python overlays. It neither waits/retries nor interrupts
another task. The owner JSON is informational; the flock is the authority.

Use a new seed/output for each separately reviewed run. `prerequisites` mode
measures actual template frames/support and six native poses at source indices
`[0,78,132,186,432,504]` without advancing the world or completing work. The report
explicitly leaves actual grasp/release/carry and full playback pending. A full
`reference` plan must link that report and ROOT's subsequent actual actor/native
exit proof. The latter requires `owned_pid_absent`, `owned_native_children_absent`
and the exact `prerequisite_report_sha256`; a process cannot attest its own absence.

During a full run every attempted action, physical ownership, observed wait,
source timestamp, actual pose residual and current-state support is recorded.
Bar transport checks all intervals with8rotation/translation subdivisions,
8box corners and17shaft samples against actual native rays. This is a **sampled
kinematic swept-clearance check**, not an exact continuous convex sweep or force
simulation. Obstruction/unreachability rejects the reference rather than shrinking
the bar or silently selecting another path. Actual grasp/carry/release and the
full169-sample playback must succeed before a reference terminal can be observed.

## Views, input examples and final validation

The exercise recorder uses shared generic capture/composition and identity-label
helpers; it does not instantiate `FamilyWorld` or use its hardcoded prompt/exporter.
Every initial→final control tick saves three raw images in order **bird,human,robot**,
native timestamps, camera matrices, projected identities, hashes and actual-event
links. The external tracking view is not called a robot-eye camera. The movie is
one **SCRIPTED REFERENCE**, never an invented reference-versus-Qwen comparison.

Task input samples use this task's complete static mission/object-location map
and grammar:

```text
SUPPLY_ITEM <yoga_block|hand_towel>
RETURN_ITEM <barbell|yoga_block|hand_towel>
WAIT
```

Default bird identity labels contain only current known IDs; human/robot images
stay raw. Projection is not occlusion proof. The optional current-caption condition
requires separate native visibility attestations and filters unverified objects;
without them export fails. Private future order, next-work preference, progress,
helpful-action GT and viewer panels are excluded. No exporter sends a model request.

The native result is intentionally marked `OBSERVED_REQUIRES_INDEPENDENT_AUDIT`,
with `native_ready:false`. ROOT still needs actual owned exit, archive SHA/CRC,
current terminal/ACK/motion audit, full video decode, frame alignment and visual
inspection before marking a complete native reference or allowing model evaluation.
