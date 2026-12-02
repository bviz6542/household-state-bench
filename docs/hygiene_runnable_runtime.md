The new `run_hygiene_task_v1.py` joins the existing care workflow to a recorded
native scene and the public Qwen client. It preserves the strict old component
and reference implementations. Its explicit profile is
`hygiene_task_geometry_hypothesis_v1`: finite native ranges and the single
measured source-to-body hypothesis support an operational attempt, while
`FRAME_BOUND`, semantic frame authority and physical contact remain false.

The scene contains the original eleven assets and thirteen regions from
`layout_candidate_v2.json`. Fixtures use their authored source coordinates,
including the faucet stem mount, rather than interpreting a shifted native
body origin as a fixture region. The source candidate is never relabelled a
previously validated layout. Source placement and the old explicit
COM-zero/margin-1mm policy are recorded. Both actors have one source-defined
approach at each region; there is no layout/angle/approach search.

Motor successor `hygiene_named_approach_projection_once_v2` interprets each named
approach as a nominal station hint. Exactly one canonical SDK navmesh projection
defines its actual Navigate endpoint. Nominal/snapped coordinates, displacement
and the resulting real route are recorded. This replaces v1's 4cm-nearness
endpoint condition; it is not a relaxed grasp/reach gate. Finite endpoint, actual
path, original fixture/actor clearance, native movement, FK/grip/tip/support
and current-terminal checks remain. A far projection may subsequently fail the
original reach check. Both reference and Qwen must pin this same new motor
profile and use a fresh case/root/paired seed, retaining the v1 failed attempt.

Clock successor `hygiene_measured_native_intervals_v3` requests the same 0.1
physics seconds but counts only the actual finite positive native clock delta.
The retained v2 attempt advanced 0.096 seconds on its first call; equating the
request with elapsed time was an implementation error. Each step records both
clocks and requested/actual durations, and the uncut timeline checks frame times
against those measured intervals. Eight gesture paths and four work ACK gates
are unchanged; their actual elapsed spans are recorded independently of the
requested duration. A video frame remains a 10fps presentation frame, not proof
that native time advanced exactly 0.1 seconds. Zero/backward/nonfinite native
progress is rejected. No old source, failed case, video or consumed seed is
relabelled or retried.

Human-reach successor `hygiene_native_reach_mocap_seed_once_v4` supplies the
missing authored body pose before the unchanged same-target, 70-iteration
bounded arm FK. Exactly one pinned native `calculate_reach_pose` for left hand0
is called per transfer reach. There is no alternative pose/angle/height/seed or
manual fallback. Original/seed/refined actual EE, shoulder, root, base, feet and
target values are retained, including failures before restoration. Rigid held
placement goals determine the seed EE geometrically; their original three-point
FK objective is unchanged.

All native spherical joints and the measured root offset interpolate through
the original eight actual reach intervals, keeping the base anchor fixed.
Before subsequent walking, the same eight-interval motion returns to the pinned
native stop pose; a low reaching pose is never instantly reset into a gait.
Original 2.5cm hand/target and visual-foot/floor gates remain. These are authored
kinematic motions, with force, skin contact, anatomical safety and foot planting
unvalidated. Both policy arms must pin this same new profile with a fresh case.

Camera profile `hygiene_current_geometry_fixed_candidates_v4` supplies a
task-local current-native ray callback to the unchanged shared fixed candidate
selector, using the existing exercise rule. Hits on the current target actor
are excluded; an intervening current wall/fixture rejects that candidate.
Selected candidates, all attempts and raw ray checks are recorded. It does not
change actors/objects, use future state or annotate hidden GT. If every fixed
candidate is obstructed, the selector's honest blocked-fallback flag remains;
ray clearance is not a claim that every face/tool pixel is unobstructed.

Reach successor v5 keeps the same one native seed, original target/FK and eight
full-pose intervals. The retained v4 input stop-pose foot proxies were already
47.8/74.7mm above the navmesh reference, outside the static work-pose 40mm band;
the accepted reach endpoint was inside that band. A transition now uses a
fixed envelope derived once from its exact measured start/end proxy minima:
the original floor-minus-5mm lower bound and per-side upper
`max(start_min_y,end_min_y,floor+40mm)`, with the existing 1e-5 numeric readback
tolerance only at the upper endpoint. No root height, target, pose or IK result
is corrected. The same rule applies on return to the native walking stop pose.
Actual WORK gestures retain the original absolute static-foot check. This
distinguishes an authored transition from static standing and does not assert
physical foot planting, skin sole contact or correctness of the old stop pose.

Reference mode uses the existing adaptive human and robot heuristic. Qwen mode
replaces only the robot choice. Both execute actual navigation, bounded FK,
no-force same-ID native acquisition, measured fixed EE attachment and release
to an actual `is_on_top` support. A tool cannot be teleported to its destination.
The original eight nonstatic measured gestures and all four actual work ACKs
remain necessary, including the brush-rest/paste/brush/cup single-grasp order
and the post-drying used-towel release. This is an authored kinematic care
abstraction, not liquid, skin, oral contact, force closure or biological cleaning.

Qwen sees exactly the saved bird/human/robot current images, static public
mission and full thirteen-command grammar, plus the last eight own execution
ACKs. Native time is unchanged during inference. Illegal output or a rejected
transport gets negative own feedback and twelve actual passive ticks; it does
not commit work. Human fallback still fetches/returns physically. Private
human preference, future tool needs and helpful-action diagnostics never enter
the model call. Reference heuristics are explicitly not optimal GT.

ROOT supplies one byte-pinned plan with `kind=hygiene_task_runtime_v1`, explicit
mode, case_id/output, profile, source_sha256, runtime/layout path+SHA rows,
runtime_file_sha256, descriptor_proof metadata/parent_launch rows,
predicate_source row, seed, private_policy, observation_condition,
control_budget and model_choice_budget. The old SDK metadata/parent bytes and
all original external asset/config/collision bytes are checked before Env.
The separate parent contract controls paired seed authority and the shared
kernel lease; this child does not reserve seeds or start a model server.

```sh
NATIVE_PYTHON scripts/run_hygiene_task_v1.py --repo TASK_ROOT \
  --plan FROZEN_CASE_PLAN --plan-sha256 EXACT_RAW_SHA \
  --parent-control SHARED/outputs/operator_records/CASE/parent_control.json \
  --parent-lock-fd INHERITED_FD --execute
```

The direct parent must hold the shared GPU0 OFD through server and child exit.
Its control keys are `pid`/`parent_pid`, `shared_gpu0_fd`/`inherited_lock_fd`,
`shared_lock_path`/`shared_lock`, plan_path/plan_sha256, contract_sha256 and
actual_command. The case plan's `parent` uses `pid`, `shared_gpu0_fd`,
`shared_lock_path`, contract_sha256; `contract={path,sha256}` points to the
ROOT main manifest. `control_repository` is the shared checkout. Output is
exactly fresh `TASK_ROOT/outputs/<case_id>`, never reused.

`hygiene_task_<mode>.mp4` records one frame at native tick zero and every actual
control interval, with no final hold or omitted interval. Raw three-view
inputs and viewer overlays remain separate. `frame_metadata.jsonl`, model
responses/token IDs, actual gesture samples, current support measurements and
workflow events align choices/ACKs to native time. Result becomes
`CURRENT_TERMINAL_VERIFIED` only after all four works, all final supports, all
native slots empty, no pending leases, owned Env close and encoded/raw timeline
verification. Failures preserve partial video, raw geometry, result and cleanup;
an initialization or FK failure is not automatically a Qwen policy failure.

No full native attempt of this new profile has run during CPU implementation.
Geometry, route, reach, support and all eight motions can still reject the first
real attempt. Preserve its seed/source/plan/video, and make a new version and
case for a runtime repair instead of relabelling or retrying it.
