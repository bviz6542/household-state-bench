# Project working rules

- Follow the current [research scope](docs/research_scope.md): benchmark and
  diagnose unmodified pretrained VLMs, then improve inference without SFT/RL/
  LoRA or learned-head training. Existing training experiments are historical
  and excluded from the main presentation. The user's newer scope overrides
  earlier training authorization.

- Read `docs/task_authoring_rules.md`, `docs/visualization_rules.md`,
  `docs/family_inference_protocol.md`, and `docs/templates/task_checklist.json`.
  The versioned family scenario is a worked structural example, not a mandate
  to replace another scenario's agreed goal with the same sequence.
- Recover the user's existing task definition, assets and motions before
  improving them. Historical final-state cases are preserved source material;
  they do not override later user agreements.
- Keep task definitions in `benchmark/scenarios/<versioned_scenario>/` and
  synchronize packaged resources with `scripts/sync_scenario_resources.py`.
  Separate public mission/observations from private human policies and GT.
- Work in a task-specific branch/worktree. Coordinate shared-file changes.
  Before every push, commit local work, `git pull --rebase origin main`, resolve
  conflicts and validate the combined tree. Never force-push a shared branch.
- Native execution is on **Pro6000 physical GPU0 only**. Check the current owner
  and coordinate access before launching; never duplicate a live run, signal an
  unrelated process, or use another GPU. CPU authoring may run locally.
  Each independent GPU task group holds
  `outputs/operator_records/pro6000_gpu0.lock` with a kernel flock for its whole
  lifetime. One parent holds it across its owned model server and native workers.
  `gpu0_current_owner.json` records the owner but is not a lock. CPU downloads,
  installation and dependency waiting do not hold the GPU lock.
- Preserve failed attempts and consumed seeds. A checklist passes only with
  actual evidence. A scripted native reference is not a VLM/RL result.
- Finish a complete, uncut reference video and input examples before claiming
  a scenario is ready for model evaluation. Keep model-input images separate
  from viewer progress/GT overlays. Label semantic packing and authored motions
  according to their actual implementation.
- Preserve `vendor/household_state/` and upstream source provenance. Keep large
  datasets, weights and generated media external; retain licenses and hashes.
