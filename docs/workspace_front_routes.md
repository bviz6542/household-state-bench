# Fixed workspace frontpoint diagnostic

## Actual v2: all five planned measurements completed

The role-specific successor ran once on 2026-12-01 with new seed `104720004`
under its separately frozen plan. It returned `COMPLETE_WITH_BLOCKED_POINTS`:

| Planned work endpoint | XZ snap displacement | 4cm gate | Path query |
| --- | ---: | --- | --- |
| Prepare laptop, old desk | 0.000000064m | PASS | Found, start=end, 0m |
| Install keyboard, new desk | 0.772349m | FAIL | Not attempted |
| Install mouse, new desk | 0.448074m | FAIL | Not attempted |
| Configure laptop, new desk | 0.233329m | FAIL | Not attempted |
| Typing, new desk | 0.233329m | FAIL | Not attempted |

The five rows contain four unique coordinates: configuring and typing share
one endpoint. Four gate failures do not establish four failed path searches.
No actor walked or performed work during these measurements. Exact before and
after state files match; clock and video frames stayed at zero. The constructor
had already initialized the scene and placed the actors before that baseline.

The recomputed navmesh was saved once (26,484 bytes, SHA256
`62bdf24b644cd40e9be655d362353760e1319081d0dfd09ce728af9ce80f727f`).
The owned environment closed, the child exited with code 0, both owned PIDs
were absent, and the global lock was available at the recorded observation.
The 87-file PC archive passed CRC/all hashes and a separate raw consistency
review. [Exact small metadata](evidence/workspace_front_routes_v2/) preserves
the negative gates. The input layout, thresholds and previous attempts were
unchanged. This establishes neither task success nor a full reference video.

The blocking geometry's cause remains unresolved. The original source-only
AABB calculation is insufficient to identify the navmesh obstacle. Upstream
[Habitat-Sim v0.3.3 source](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/src/esp/sim/Simulator.cpp#L765-L864)
combines stage geometry with static-object collision assets and their visual
transforms for recomputation. That source context is not proof of the exact
installed binary's implementation or the cause of these four gates. The saved
mesh can be inspected before authoring a separate explicit approach/layout
candidate; no automatic coordinate or radius search is authorized here.

## Actual v1 attempt: stopped before measurements

On 2026-12-01, the independently reviewed v1 child ran once with seed
`104720003`, parent PID `3890832` and native PID `3890842`. It initialized the
scene and performed the constructor's initial placements, then failed while
recording the paused baseline: `world_state` read the humanoid-only
`offset_transform` field from `SpotRobot`. The partial error snapshot hit the
same error. **No fixed-front query or navmesh dump was produced.** This is an
implementation error, not evidence that a route is blocked.

The child closed its environment and exited with code 1. Both owned PIDs were
absent and the shared lock was available at the recorded observation. Clock,
work, video frames and model calls remained zero; constructor placement did
occur. A before/after query-invariance comparison was not completed. The failed
source and consumed seed are preserved and must not be rerun. A separate role
snapshot successor is being prepared; geometry, layout and gates are unchanged.

The PC archive contains 81 files / 618,182 bytes, SHA256
`4f6d3e815d8e69ca1a6984f49a7f9aa6fc61e73add499e7629c190962bed7b20`.
CRC and every member hash passed. Small exact metadata copies are in
[`docs/evidence/workspace_front_routes_v1/`](evidence/workspace_front_routes_v1/).
No complete task reference or model performance result is established.

The separate [`v2 source`](../scripts/probe_workspace_front_routes_v2.py)
records native root, base, joints and grasp state for both frozen actor roles.
Only the humanoid must provide `offset_transform`; the Spot role records its
explicit non-applicability. Missing humanoid state still fails closed. Four new
CPU regressions, Python 3.9 syntax and an independent exact-source review passed.
The fixed-query geometry and thresholds are unchanged. That earlier source-only
checkpoint predates the actual v2 measurements above. Its review packet is in
[`evidence/workspace_front_routes_v2_source/`](evidence/workspace_front_routes_v2_source/).

## Intended measurement protocol

This child is a diagnostic, not a reference execution or model test.
It preserves the reviewed 17 workspace files, the original layout, `.625m`
front offset, `.04m` XZ snap gate and constructor navmesh overrides (radius
`.25m`, height `1.5m`, climb `.20m`, static objects included). No old attempt or
seed is replayed. A new ROOT-reviewed operator, source review, actual SDK pins,
global seed inventory and separately frozen plan are still required.

The unchanged constructor initializes the environment, replaces furniture,
creates the task props, recomputes its navmesh and performs its original two
initial actor placements. Those operations happen **before** the query baseline.
The child then saves one navmesh file and measures the five hypothetical work
frontpoints in fixed order: prepare laptop, install keyboard, install mouse,
configure laptop, typing. It takes one current-human-start snap and one endpoint
snap per point. It never calls `route`, `setup_probe`, pose fitting, render,
transport, work scheduling, `step`, random sampling or a model in this phase.

Every attempted desired point and every returned raw snap is saved before its
gate decision. Nonfinite components are the literal strings `NaN`, `+Infinity`
or `-Infinity` with per-axis finite flags; they are never changed to zero. A
failed point does not stop the other fixed measurements. A path query is made
only for finite start/end coordinates and an endpoint passing the original
gate. All path results use the same saved current-human start. An API exception
stops collection as an error and preserves the partial raw file without retry.

The child compares exact before/after clock, declared objects (including hidden
replaced furniture), actor native roots/joints/offsets, grasp state, workflow,
jobs and logs. It closes its owned environment even if this check fails. A
normal completed negative is `COMPLETE_WITH_BLOCKED_POINTS`; completing all
five records is distinct from all points passing. Neither result establishes
task success, human pose validity, full-body clearance or a complete video.
These five hypothetical future work locations are private diagnostic records,
never model-input captions or observations.
The old world's `SETUP_ONLY` close record is bookkeeping only; the new child
record is the authority for the diagnostic scope, with `native_ready=false`.

The current official [PathFinder API](https://aihabitat.org/docs/habitat-sim/habitat_sim.nav.PathFinder.html)
documents `save_nav_mesh`, `snap_point` and `find_path`. This page is not proof
of installed 0.3.3 compatibility. The CLI must first measure the actual SDK
class/MRO, exact loaded wrapper/extension file hashes and required C-backed
descriptors without constructing an environment. Missing required descriptors
give `UNSUPPORTED_PRE_ENV`. The old `acbe6f49` binding source was not available
in the local packet and could not be retrieved by the bounded web inspection.
No installed-revision equivalence is claimed.

The latest `nav_mesh_settings` property is optional. If absent, it is recorded
as `NOT_EXPOSED`, along with the unchanged constructor hash and declared
overrides; there is no substitute API call. Available documented fields are
recorded, with missing/read-error fields kept explicit. The exact saved navmesh
is retained; complete runtime-setting reconstruction is not claimed.

The new child requires a parent control record, an inherited FD for the shared
kernel GPU lock and the parent's exclusive global seed reservation. It also
owns a separate task-local lock and exclusive local ledger. It closes its FD
without unlocking the parent's shared open-file description. This narrow guard
is new source and needs independent review; it is not a launcher or authority
to run. The preparation skeleton keeps seed, runtime and output unset.
