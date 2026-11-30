# Family native reference: execution and evidence

The four-bag driver is a **scripted kinematic native reference**, with no VLM
calls, optimizer steps or reward learning. Native navmesh paths, forced same-ID
grasps and authored joint poses are explicit abstractions. Twelve items are
packed seated. Bag selection and finishing use standing walking/reaching/carrying.
Sitting/standing changes are kinematic posture changes; physical contact,
comfort, cloth, zippers and bag-interior manipulation are not validated.

The checked-in definition is now `NATIVE_REFERENCE_VALIDATED_PRIMARY_POLICY`:
one complete primary-policy run passed all ten independent saved-evidence checks
and actual video decoding. `native_ready=false` still blocks a general model
release; this is not Qwen evaluation or training. The experimental
[Qwen adapter](family_qwen_evaluation.md) and [three-pilot controller](family_qwen_pilot.md)
are source-available; no actual model run is registered here.

## Actual primary reference: run08

The Pro6000 run at
`/home/users/junwoojung/household-state-bench/outputs/family_reference_run08`
used seed `104600107`, private policy `private_priority_01` and physical GPU0.
It completed 4 SelectBag, 12 seated PackItem, 4 FinishBag and 4 deliveries in
274.6 native seconds (2,746 control ticks). All 16 native IDs were preserved;
the final four entrance-floor bags were non-overlapping and both hands empty.

The 64,324,986-byte source video was actually decoded: 2,767 frames at 10 fps,
1600×1200, including frame zero/every native tick and a 20-frame final hold.
Video SHA-256:
`148661acb172569c9a53144664bf56108eebdac9046b2c4eb6f4651584470a4f`.
The unchanged [independent audit](../benchmark/scenarios/family_travel_packing_v2/primary_policy_native_audit.json)
has SHA-256
`b6ccf23df105980e654e4ebe917c57ba8eb9eeb60174f383ede64ea8d6a7ce86`.
The concise [evidence record](evidence/family_reference_run08.json) includes the
archived source/config hashes and external artifact location.

All seven preceding failed engineering attempts, `family_reference_run01` through
`family_reference_run07`, were preserved. Source/layout changed during debugging;
these attempts are not policy evaluations or a success-rate denominator. The
run08 `source_snapshot` identifies the code that actually executed. Later camera
or ID-label refinements are not retroactively validated by its movie. Other
human policies/position variants and actual Qwen/training runs remain unvalidated.

## Authorized environment

Use Pro6000 **physical GPU 0 only**. The guarded launcher checks
`CUDA_VISIBLE_DEVICES=0`, GPU UUID
`GPU-87736b57-143b-db07-62c0-3ab60b4165d8` and at least 4096 MiB free memory.
It does not authorize another GPU or kill other processes. See the installed
[Pro6000 resources](pro6000_setup.md), [runtime dependencies](runtime.md),
[authoring rules](task_authoring_rules.md) and
[reusable checklist](templates/task_checklist.json).

The deployed checkout is `/home/users/junwoojung/household-state-bench`.
Existing native environment/PARTNR assets are under
`/home/users/junwoojung/hri-proactive-poc-20261126`; the reviewed runtime JSON
selects their exact paths. Set `NATIVE_PY` to its actual Native3.9 interpreter and
`RUNTIME` to the reviewed installed paths JSON. Do not substitute a generic
system Python or infer missing external model/data files from this repository.

## Freeze a fresh attempt

Before each attempt, record the reviewed source commit/hashes and runtime,
asset/layout hashes, policy and a genuinely unused seed. Check both the
operator's history and `outputs/operator_records/family_seeds/`. A missing local
seed file alone does not prove that a seed was never used elsewhere. Setup and
full runs consume **different fresh seeds** and output directories. Never
rerun a consumed seed, edit an in-progress attempt, overwrite output, or delete
a failed attempt. The launcher refuses existing output/seed registry files.

The following Linux shell commands require explicitly chosen existing paths and
fresh attempt values; no sample number is asserted to be an unused seed:

```bash
REPO=/home/users/junwoojung/household-state-bench
: "${NATIVE_PY:?Set the reviewed Native3.9 interpreter path}"
: "${RUNTIME:?Set the reviewed runtime-paths JSON}"
: "${SETUP_SEED:?Set a confirmed-unused setup seed}"
: "${FULL_SEED:?Set a different confirmed-unused full-run seed}"
: "${SETUP_OUT:?Set a new absolute setup-output directory}"
: "${FULL_OUT:?Set a different new absolute full-output directory}"
export CUDA_VISIBLE_DEVICES=0

env -u PYTHONPATH -u PYTHONHOME "$NATIVE_PY" "$REPO/scripts/run_family_reference.py" \
  --repo "$REPO" --runtime "$RUNTIME" --out "$SETUP_OUT" \
  --seed "$SETUP_SEED" --setup-only

env -u PYTHONPATH -u PYTHONHOME "$NATIVE_PY" "$REPO/scripts/run_family_reference.py" \
  --repo "$REPO" --runtime "$RUNTIME" --out "$FULL_OUT" \
  --seed "$FULL_SEED" --private-policy private_priority_01 --max-seconds 500
```

The setup probe is native initialization/pose inspection, not a complete task.
A passing setup does not establish item-supply reach, actual packing or final
delivery. The full reference uses two input slots, 4-second packing work and
1.2-second finishing thresholds in native simulation time. Timers alone never
commit work. Both actor ownership and actual grasp/release/support must be
acknowledged. Visual hiding occurs only after explicit semantic packing commit.

## Audit a completed process on CPU

Wait for actual process exit and inspect the exit status separately. After the
owned environment is closed, run the independent CPU auditor:

```bash
"$NATIVE_PY" "$REPO/scripts/audit_family_reference.py" \
  --run-dir "$FULL_OUT" --decode-video
```

Default output is `$FULL_OUT/independent_audit.json`. A failed audit is saved as
`FAIL` and returns exit code 1. Existing receipts are never overwritten; to
repeat after an auditor change, choose a new `--out` receipt path and keep both.
`--decode-video` is required for accepting reference evidence: it counts actual
encoded frames and verifies 1600×1200 at 10 fps. Omitting it leaves video decode
unverified even if saved-record consistency passes.

The audit cross-checks all 20 human work completions, conditional actual WAIT,
16 preserved native identities, grasp/release order, twelve seated endpoint
pairs, exact semantic contents, four entrance-floor targets/non-overlap, empty
hands, frame zero/every subsequent tick and twenty trailing hold frames (2
presentation seconds with no native time). It hashes the original video and
required saved evidence. Camera/progress overlays are presentation material;
they are not the three raw VLM inputs.

CPU receipt consistency is not a new physical re-simulation. An
`owned_environment_closed` receipt proves the launcher's close path ran; it is
not external OS process-exit proof. Preserve the actual exit record separately.
Do not convert a failed first attempt or a shorter pilot into reference success.

## Evidence-registration procedure

The validator supports explicitly scoped primary-policy evidence without
claiming a model-ready benchmark. Run08 is registered using this procedure.
After verifying an actual complete run and
decoded independent audit, copy the **unchanged** audit receipt into
`benchmark/scenarios/family_travel_packing_v2/primary_policy_native_audit.json`
and its matching packaged scenario directory. Keep the original external run
and video identified by the receipt hashes. Do not create a placeholder PASS.

Then update the definition deliberately:

```json
{
  "status": "NATIVE_REFERENCE_VALIDATED_PRIMARY_POLICY",
  "validation_status": "NATIVE_REFERENCE_VALIDATED_PRIMARY_POLICY",
  "native_ready": false,
  "native_reference_evidence": {
    "scope": "scripted_kinematic_native_reference",
    "private_policy": "private_priority_01",
    "audit_receipt": "primary_policy_native_audit.json",
    "audit_receipt_sha256": "REPLACE_WITH_THE_ACTUAL_UNCHANGED_RECEIPT_SHA256"
  }
}
```

Set `evaluation_plan.validated_complete_native_reference_runs` to 1,
`roles.human.seated_pose_native_validated` and
`initial_setting.new_layout_validated` to true, scoped to that one primary
reference. Leave `native_ready=false`, general model release/evaluation pending,
the experimental adapter explicitly source-available, and
`new_Qwen_runs=0` / `new_training_runs=0`. Also synchronize the packaged JSON
and catalog/checklist status records. This is one privileged scripted reference,
not three-profile validation, model evaluation, held-out generalization or a
learned collaboration result.

`validate_family_definition()` reads the bound receipt, checks its SHA and all
ten PASS groups, actual decode, primary policy and zero model/training scope.
Without accepted evidence, pending status must keep count 0 and no evidence
descriptor. The optional `evidence_root=` argument exists for isolated CPU
contract tests; ordinary validation resolves evidence inside the scenario root.
The current registered result is the single bound run08 receipt above; source
availability alone never promotes another run or policy.
