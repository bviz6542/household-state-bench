# Home workspace relocation v2

The temporary shared work table is needed for the household meal. A person
prepares their in-use computer setup, moves it to the dedicated desk, installs
the arrived equipment, checks work and clears the loose USB cable from the old
table. This is an authored household reason, rather than a quotation of an
earlier agreement. The historical9505 final-position placeholder is preserved.

The implementation is **CPU_CONTRACT_TESTED**. Its new native layout, work
cycle, complete reference and model evaluation have **not run**. Historical
workspace evidence does not pass this version's checklist.
The layout/hypothetical working-pose probe is source-reviewable. Bounded
transport reach is now implemented in source, but its real native fits have not
run. Full reference execution is blocked before Env creation until an exact
independent full-source **and prospective-candidate** review passes. Historical
force-snap/destination pose setters alone do not establish transport capability.

## Goal and choices

Four movable task objects start released on `old_desk`: `laptop`, `keyboard`,
`mouse`, `usb_cable`. The first three belong on `new_desk`; the cable belongs
in the measured `cable_storage` zone on that desk after work verification.
Monitor and dock are already on the new desk. Two desks and one contextual
chair bring the full logical instance count to nine, using eight templates.

The person performs `prepare_laptop`, `install_keyboard`, `configure_laptop`,
`install_mouse`, `typing`. Work uses standing native two-arm reach/FK and a
small authored wrist/finger cycle. Measured hand reach, current released device
support, ownership, a valid native-time interval and an explicit ACK are all
required. This represents personal work; it does not execute an OS, keys,
electricity, connectors, flexible cables or a physical laptop hinge.

Each work phase records actual native joint values and wrist/finger scene-link
rotation matrices relative to its start. At least three measured samples,
joint-component change >=.005 and native-link rotation-element change >=.005
are required before commit. A stationary pose with a completed timer, a bare
Boolean ACK or a quaternion sign change without native link motion cannot pass.
These are native skeleton/FK measurements, not verified skinned-vertex motion
or physical keyboard/skin contact. Raw baselines, samples and the typed same-ID
human ACK remain available for independent arithmetic checks.

Both actors may carry ready unclaimed devices. Preparation makes the laptop
movable. Keyboard and mouse can move in parallel with preparation. Private
human priorities choose among work that is actually possible on arrived
objects; they cannot wait for an invisible fixed next item. After typing, either
actor may physically move the existing cable. The scripted reference lets the
free human claim this cleanup before the reference robot schedules another
job. This is ordinary ownership, not a ban on robot cleanup.

The complete robot grammar remains public regardless of current preconditions:

```text
MOVE laptop new_desk
MOVE keyboard new_desk
MOVE mouse new_desk
MOVE usb_cable cable_storage
WAIT
```

Initially either keyboard or mouse transport can help. Later a ready laptop,
another available device or eligible cable cleanup can be useful. These are
evaluator sets, never model masks or highlighted answers. Runtime rejects
claimed, held, unprepared or prematurely cleaned-up objects without rewriting
the model output.

Completion checks the **current** four released supports, all five work ACKs,
old-table task occupancy cleared, both grasp managers empty and zero pending
claims/work/jobs. A past success flag is insufficient.

Transport is an explicit kinematic reference. One fixed front approach is
declared per item/station; there is no radius/angle fallback. Native Spot arm FK
uses its actual scalar joints and limits; human arm/spine FK holds the base
fixed. Plans are restored before execution, then applied over at least eight
recorded control intervals. Every EE step is bounded and actual hand-to-grip
distance must be <=.08m before a same-ID force grasp. The measured object pose
is retained through calibrated attachment; native force-snap intermediate
effects are logged, not presented as contact-force manipulation.

Carried yaw follows bounded actor turning and the same declared grip point.
Release first reaches the destination root/grip anchor through actual FK,
checks <=.08m hand/root distances, then desnaps. **No object-pose setter or
correction is applied after release.** Current native support, nine fixed
downward rays and empty gripper evidence must agree. The arm retracts through
its recorded bounded path before the job ends. This is neither a dynamic
native `Place` skill nor a force/contact/continuous-clearance proof.

## Original resources and native representation

`assets/workspace_relocation_v2.json` pins every original mesh/config/source.
All selected models retain CC0 evidence. The open laptop is the one newly
staged original model (2,207,976B). Existing `ready_table` and `packing_chair`
mesh **and config** bytes exactly match the earlier desk/chair collection; they
are reused for two desks and one chair. The other five device models already
exist in `home_workspace_assets_v2`. No scale or mesh edits are made.

Only one open rigid laptop is spawned. Its actual native ID stays constant
throughout. Preparation does not silently hide it or swap it for a closed
model. Closed-laptop resources remain historical optional assets, not an active
invisible duplicate. Native template policy explicitly fixes author-frame
COM=[0,0,0], disables auto COM recentering and sets margin=.001m; native mass is
preserved. Original/effective attributes and actual collision/render bounds
are logged. These declared overrides are not proof of contact-force validity.

The scene is a declared custom layout: old `table_10`, `table_32` and their
four chairs are replaced in memory by the original LINEA desks and contextual
chair. Source scene files stay unchanged. Original source assets are not
arbitrarily resized. Added static props require a new checked navmesh. The
first probe checks supports, conservative mesh AABB separation and all five
hypothetical work poses, then restores human/objects/workflow without advancing
the control clock. Such a probe is not a completed task.

`definition.json/prospective_layout_candidate` records the new candidate chosen
analytically **before any new native outcome**. It uses the original metric
mesh envelopes, keeps the two desk centers, places working devices on a front
row and reserves distinct context/storage areas. Movable yaw is not a goal or
an ergonomic-alignment claim. Initial/carried orientations are recorded. The
single front approach must snap to navmesh within .04m or fail; there is no
automatic offset/angle search. Five actual work poses must keep devices upright
and in front of the person, and encoded-camera inspection must reject
behind-screen/upside-down use. Authored front axis +Z is explicit, not inferred
from a generic template `front` label. Actual native/visual proof is pending.

External native inputs are explicit runtime paths: PARTNR root, complete house
scene/config/stage/navmesh dependencies, metadata, source dataset, Female0 URDF
and motion data, Spot dependencies and native Python3.9. Native/system Python
overlays stay separate. Existing motion inventory601b8b… pins the recorded
Female0 motion bytes; new reach validity is still a task-specific native check.

## Capture and reproduction

Every reference control tick saves exactly three simultaneous raw views in
`raw_frames/`: bird, human and robot. The latter two are explicitly external
tracking cameras. The human work camera follows the actual current target,
never a future private target. Capture may not advance simulation time.

Task-owned input exports use the workspace neutral prompt and IDs. Default
bird identity captions contain known IDs only; raw vision is also available.
Human/robot input images remain raw. Projection alone does not prove occlusion
visibility, which is recorded. Viewer progress/durations/readiness/private
priorities never enter the saved prompt or selected three images.

`workspace_reference.mp4` is uncut tick0 through actual stop, including idle and
failures. Its tagged20-frame trailing hold advances no native time. Per-frame
metadata links all three raw PNG hashes, camera matrices, native tick/time and
action ACK record. Native human work joint/hand samples are retained separately.
No VLM or learning is run by this reference.

Every control step records `get_world_time()` before and after the explicit
physics step. Work and WAIT intervals use this **measured difference**, never
the requested `.1s` as elapsed time. Nonpositive or unexpectedly large clock
jumps fail closed. Dispatch must not secretly advance the clock. Movie FPS,
nominal control requests, actual native intervals and wall time stay distinct.

CPU checks:

```shell
PYTHONPATH=src python -m unittest discover -s tests -p 'test_workspace_*.py' -v
```

ROOT reviews sources, pins a fresh unused seed with local+remote inventory and
coordinates the serial Pro6000 GPU0 window. The one-shot runner requires the
shared kernel flock, exact authorized GPU UUID, >=4GiB admission, explicit
runtime paths and a fresh output directory. It never waits/retries, signals
another job, downloads or starts a model. Example **only after those gates**:

```shell
CUDA_VISIBLE_DEVICES=0 <native-python> scripts/run_workspace_reference.py \
  --repo <repo> --runtime <native_paths.json> --out <fresh-probe-output> \
  --seed <ROOT-unused-seed> --seed-inventory <receipt.json> \
  --seed-inventory-sha256 <exactSHA> --setup-only
```

A complete reference requires the separately frozen fresh seed/output and
`--source-review <report.json> --source-review-sha256 <exactSHA>`. The report
must have `status:PASS`, scope
`workspace_full_reference_source_and_candidate` and exact `source_sha256`
rows/dictionary covering the entrypoint's `FULL_REVIEW_SOURCES`. An old
component-only review or changed source/candidate fails before Env creation.
The raw independent review is preserved in the run. This is a technical review
gate, not permission to bypass ROOT's serial GPU window or native plan freeze.
There is no automatic probe-to-full transition.
Failures and consumed attempts remain preserved. A saved-evidence check is
available through `scripts/run_workspace_audit.py`; it cannot replace external
PID exit proof, independent review or actual video decode/visual inspection.

The task checklist stays `native_ready:false` until those new actual native
layout/reference/media gates pass. Qwen27B evaluation is a further stage.
