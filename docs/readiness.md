# Readiness and release gates

For corrected family case 9501, use its [per-task checklist](../benchmark/scenarios/family_travel_packing_v2/checklist.json)
and [motion checklist](../benchmark/scenarios/family_travel_packing_v2/checklist_motion.json).
Its primary-policy scripted native reference completed as run08 and passed all
ten independent checks plus actual video decode. See the [scoped result](family_native_reference.md).
General model release stays `native_ready=false`. The actual
[image-based pilot](family_qwen_pilot_v4_results.md) and separate
[privileged current-state diagnostic](family_native_state_diagnostic_v2_results.md)
each completed 192 calls / 0 of 3 tasks, with no training. The
[public-mechanics control](family_public_mechanics_audit.md) is separately declared;
it does not change those results or establish release readiness.
Reuse the [authoring rules](task_authoring_rules.md) and
[checklist template](templates/task_checklist.json) for further tasks.
The final-state gates below remain relevant to the preserved historical suite.

The repository is a benchmark **research preview**, not a newly validated native
evaluation release. This status is intentional and machine-readable in the
refined blueprints (`native_ready: false`, `seed: null`).

## Implemented and checked on CPU

- Five refined task/asset definitions with the pinned final-state protocol.
- Exact public/private projection boundaries and complete action menus.
- Blueprint compilation, consistency validation, and portable packaging.
- Asset source/hash/rights inventory; unchanged source runtime provenance.
- Actual source mesh vertex decoding for 39 asset bindings and source support
  metadata; a separate 9502 geometry-survey plan and guarded native worker.

See [native authoring](native_authoring.md) for the toolchain. The first separate
authoring survey has now run on Pro6000 with preserved raw evidence, cleanup and
process-exit proof. It does not author new task poses or make a task native-ready.
Its authoring seed is consumed; no benchmark evaluation seed is assigned.

CPU validation cannot establish geometric feasibility or task success.

## Required before a refined native evaluation

1. Bind the new objects to actual native instance handles and metadata categories.
2. Author full initial poses and exact support/receptacle bindings. Check COM,
   collision bounds, released support, and non-overlap without silently resizing
   or replacing an object to obtain success.
3. Check every relevant destination, robot/human approach, navigation, grasp and
   release. Initial-support labels alone are insufficient.
4. Check real packing geometry, non-overlap, current native `is_inside`, exact
   contents, and the carried-bin relation. A closed bag scan is never a container.
5. Execute and preserve a successful new native reference. The privileged
   reference's access to the private human plan must be disclosed.
6. Freeze the authored episode dataset, source and asset hashes, model revision,
   decoding settings, initial/camera pairing, budgets and fresh seeds before a
   model evaluation. Require actual owned-process exit before a subsequent job.

No seed is assigned by this preview. Do not replay consumed historical evaluation
seeds as development attempts or inherit historical scores into the refined suite.

## Evaluation reporting

Report current physical-goal success, actual ACK/identity/grasp/release evidence,
termination reason, and native elapsed ticks. Keep successful, failed,
unsupported, and infrastructure-interrupted attempts distinct. Compare completion
time only for matched successful pairs; deadline ticks are not successful
completion times. Include ties and negative help.

This repository does not establish generalization to unseen homes, tasks or real
humans, a visual contribution, RL gains, contact dynamics, or superiority over
Habitat 3.0/PARTNR. No new training is part of repository creation.

## Actual initial-placement prerequisite

Case 9502 additionally passed a separate one-attempt 12-object initial-placement
check on Pro6000 GPU0. Each original snap returned true, declared support was
observed, and the native scan reported no task-pair penetration. This is one
zero-step initialization; it does not validate a full authored task reset, goals,
navigation, grasp/release, PACK, carry or reference performance. See
[the actual scope and records](native_initial_placement.md#actual-single-attempt-on-pro6000).
The full task remains `native_ready: false`.
