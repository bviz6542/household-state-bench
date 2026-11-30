# Native authoring: first geometry milestone

Adding family-trip and static reference-context resource files intentionally
changed `assets/manifest.json`. The old `authoring_plan.json` and intermediate
`authoring_plan_after_family_resources.json` retain their original source locks.
Use `authoring_plan_after_reference_context.json` for the current unfrozen 9502
survey draft. Only the inventory source hash changes from the intermediate
draft; no native input pose, seed, surveyed geometry or execution result is
added. Frozen survey and placement evidence remain unchanged. This draft is
not a family-reference execution plan.

The first target is **9502 dinner preparation**. Its six loose dining items,
four kit items and two real open bins still have 15 final predicates. Those
task definitions and the source action/success protocol are unchanged.

**Current scope:** CPU geometry evidence, a source-only draft plan, and a guarded
one-shot native survey implementation. A real new survey, object placement,
collaborative reference and model evaluation are not yet validated.

## 1. Inspect the authoring inputs on CPU

From the checkout, using the CPU package's Python 3.10+ environment:

```sh
hsb native validate --plan benchmark/native_authoring/authoring_plan_after_reference_context.json
hsb native plan --case 9502 --out outputs/9502-survey-draft.json
```

The second command refuses an existing output file. It assigns no seed and
starts no native process. It records all 12 requested asset slots, logical
initial supports, source furniture handles and exact file hashes. New object
handles, world positions and orientations stay null.

Read [the asset evidence](native_asset_feasibility.md). Render/collision mesh
positions have been decoded on CPU, but source axes and implicit native COM
handling require direct inspection. In particular a plate's thin source axis
does not by itself establish its native vertical axis.

## 2. Bind an existing isolated native environment

Copy `scripts/native_paths.example.json` to a new local runtime-path file and
replace every placeholder with verified absolute paths on the user-authorized
Linux host (currently Pro6000). The source dataset provides the same house/agent scaffold; it is not run
as an old benchmark episode. Source assets, metadata and the installed Habitat
environment must already be present. Nothing is downloaded or installed by
this milestone's commands.

The native worker loads checked-out source with Native Python 3.9 and delayed
Habitat imports. Do not install the CPU package into that environment or add
system `runtime_overrides` through `PYTHONPATH`/`PYTHONHOME`. CPU syntax tests
check 3.9 grammar only; actual Native3.9 import/API compatibility remains a
separate server check.

## 3. Freeze only after live input and hardware checks

The operator uses `freeze_survey_plan` in
`household_state_bench.native_authoring` to create a separate frozen JSON file.
The freeze requires the exact source-dataset SHA, all runtime paths, the actual
physical GPU0 UUID, a distinct `survey_*` episode identity, a fresh explicit
seed, and source hashes for the real adapter, worker and launcher. It does not
start a job. Do not edit the checked-in draft into a purported completed run.

The unused-seed inventory receipt must have:

- `kind: household_state_bench.seed_inventory` and `status: UNUSED_SEED_CONFIRMED`;
- the exact integer `candidate_seed`, absent from `consumed_seeds` and
  `protected_seeds`;
- `inventory_scope: local_and_remote_owned_project_records` and
  `remote_inventory_completed: true`;
- `evidence.local` and `evidence.remote`, each linking an actual repository-relative
  evidence file and its SHA-256.

These are explicit operator evidence records, not an automatic assertion about
all possible external experiments. Missing remote inspection cannot be replaced
by setting a boolean in an example file. No real execution freeze or seed
reservation is included in this preview.

## 4. One manual, guarded survey

On the authorized Linux host, with the CPU/system interpreter:

```sh
python scripts/launch_native_survey.py \
  --plan outputs/9502-survey-frozen.json \
  --plan-sha256 ACTUAL_FROZEN_FILE_SHA256 \
  --paths outputs/native_paths.json \
  --record outputs/9502-survey.launch.json \
  --log outputs/9502-survey.log
```

The launcher validates the frozen source/seed evidence and requires a matching
physical GPU0 UUID, at least 4096 MiB free, and no other detected owned HRI
compute process. It never signals another job. Existing output, launch record
or log blocks the invocation. The child's native environment exposes the one
reviewed GPU UUID, clears Python overlays and uses only its native library root.
The worker owns the new output directory; launch records and logs are outside it.

The child constructs a **new empty-movable scene survey**, removes old object
goals/labels/states and inspects the declared house and asset templates. Each
requested template is instantiated once at its default origin, inspected and
removed before the next. This measures native bounds/COM/API fields; it does
not place the 12 task objects. No StateWorld/StateEngine, human action dispatch,
motor command, explicit environment step, snap-down, model or optimizer is used.
Environment initialization itself remains an actual native initialization and
can perform its own internal reset operations.

Raw records retain available fields, unavailable fields, partial errors, source
hashes and cleanup evidence. A worker cannot prove its own process has exited:
the operator must link the launch PID to actual exit evidence afterward.
`SCENE_ASSET_GEOMETRY_SURVEY_COMPLETE` is not a benchmark-success verdict.

## 5. What comes after a real survey

Review the actual furniture/receptacles and native asset frames, then declare
one explicit initial pose and receptacle per object in a distinct placement
plan. Preserve requested supports and raw source geometry; do not search
alternate heights, surfaces, templates or seeds until a success appears.
Only subsequent physical placement/support, nonoverlap, navigation,
grasp/release, real inside/carry and reference checks can advance readiness.

See [release gates](readiness.md). Source-only tests and an origin-bounds survey
cannot substitute for those task-level checks.

## Actual first survey

The preserved Pro6000 run completed one environment initialization and twelve
sequential, single-attempt template inspections, with 19 furniture bindings and
37 receptacles recorded. Native time stayed at 0.0 and the environment closed;
the owned process exited. Source/data hashes and all 32 evidence payloads were
checked on the PC. This is actual Native3.9/scene/asset-origin evidence, not a
12-object task reset, initial-placement result, reference or model score.

See `benchmark/evidence/pro6000_9502_scene_survey_v1/` and the
[initial-placement proposal](native_initial_placement.md) for the next bounded
step. The original survey source and consumed seed must not be rerun.
