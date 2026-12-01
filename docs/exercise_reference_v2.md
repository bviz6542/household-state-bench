# Exercise v2 execution successor

This task-local successor reuses the original 2.2m barbell and unchanged505-frame,
30fps,16.8s authored3-repetition resource. At native0.1s it applies169 exact
samples0..504 every3; it does not claim505 executed native frames. Robot supply
and cleanup run beside actual human motion. Block stretch and towel wipe retain
actual native FK/motion/support ACK gates, not timer-only completion.

`layout_candidate_v2.json` is ONE newly authored SOURCE-frame floor candidate,
not an observed layout. Each fixed zone gets one downward ray before placement;
actual stage IDs and one common floor height are recorded. Missing/blocked or
nonplanar points stop. No alternative pose, route, height or furniture search.
Actual numeric root min/max plus reviewed23b map source geometry to BODY once
for initial placement/destinations. FRAME_BOUND/anchor_ready/semantic-grip/force
contact authority remains false. Original strict helpers and failed raw remain.
Robot carry uses retained measured BODY/EE K through the installed native manager,
with actual all-EE ownership and same-ID acquire/update/release. Human deadlift
uses authored bilateral same-ID attachment with per-sample kinematic offsets;
that is explicitly not rigid physical grip or force closure.

Both modes use the same world, layout, controller and240-native-second budget:
`reference` uses the private scripted rule; `qwen` uses only the3current PNGs,
static full grammar and last8own feedback via `PublicSceneQwenClient`. It has48
choices, greedy192 suffix tokens,10-tick WAIT admission, no rule fallback.

ROOT deploys the exact reviewed source closure to
`/home/users/junwoojung/household-state-bench/task_worktrees/exercise-reference-v2`.
Invoke `scripts/run_exercise_reference_v2.py --repo <isolated> --plan <plan>
--plan-sha256 <sha> --parent-control <mode-parent-control> --parent-lock-fd <fd>
--execute` with native3.9. Parent holds the sharedGPU0 OFD across model+worker,
reserves the prospective paired case, waits and records actual exit. No child
launcher, source overwrite, retry or seed reservation runs during CPU authoring.
The plan/preflight binds exact runtime/external13roles, source/layout peer,
23b peer, descriptor2proofs, seed inventory, mode and model endpoint. This code
alone is not an executable plan or launch approval.

Every actual control tick is recorded with3raw views and uncut video. First
runtime failure is preserved, including partial-constructor0tick clip when the
owned native world can be captured. Failure/short clips are not full references.
Still pending: independent source review, fresh paired plan/runtime/parent,
actual layout/FK/native run, decoder/alignment and current terminal audit.

The r2 isolated root is `task_worktrees/exercise-reference-v2-r2`. Its task-local
`InstalledManagersV2` compares complete normalized CodeType contents rather than
marshal's reference/intern encoding. File, module, class, method and globals
identity gates remain. Each actual method records filename, flags, lines/tables,
bytecode, recursively typed constants/names and any differences before refusal.
Old6415 code, the failed105010000case and its raw files remain unchanged.

The r3 isolated root is `task_worktrees/exercise-reference-v2-r3`. The floor
identity gate now reads the strict integer `habitat_sim.stage_id` export from
the already byte-verified loaded SDK, following upstream PARTNR's floor helper.
It records that value and the verified module paths, requires each unchanged
single down-ray to hit that exact ID, and uses the same ID in released-support
checks (including the mat destination). The layout's historical `[-1]` entries
are declarations only. Heights, five XZ points, common-plane tolerance, native
routes, support rays, FK and carry-sweep gates are unchanged. The old r2 failed
case/seed105010010 is preserved; this correction is not native task success.
