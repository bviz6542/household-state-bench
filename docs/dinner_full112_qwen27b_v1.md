# Full112 dinner: prepared Qwen27B evaluation bridge

This source is CPU-tested and **not executed**. It adds no training, new task,
reference replay, geometry repair or changed human motion. ROOT must independently
review/freeze it and coordinate one actual GPU0 group before execution.

The bound reference is `docs/evidence/dinner_motion_connection_v9/full112/execution_freeze.json`:
V8 five ingredients, seven settings, two soup bowls, knife/board cleanup,
`private_dinner_priority_03`, `natural_v9` preparation and `legacy` portioning.
Wash/chop/final stirring stay5/4/25seconds, each portion12seconds, deadline900native
seconds. The original source320293e and failed attempts remain preserved.

The new17-command catalog extends the existing V8 public sample contract:
five `SUPPLY_INGREDIENT`, seven `PLACE_SETTING`, two `DELIVER_FILLED_BOWL`,
two `CLEAR_USED_TOOL`, and `WAIT`. The pot stays on the stove; no old `SERVE_POT`
command is silently reused. The unchanged workflow authorizes the actual claims,
processing, filled-bowl delivery and cleanup. The static catalog is never masked.

Qwen receives three same-tick images: overview plus the existing setup-fixed
kitchen camera as bird, then current raw human/robot views. Known IDs/fixed region
names are projected only on bird, with source images/cameras/affines preserved.
No readiness, human policy/future, evaluator state or reference action is passed.
The static mission declares all roles/dependencies and the actual last8own ACKs.
Greedy192tokens/thinkingFalse use ROOT's already running pinned original27B server.
Each request, raw response, suffix IDs, dispatch, actual ACK and native time is saved.

After64choices, no new robot choice or fabricated WAIT sample is created. Existing
native/human work continues, with every interval recorded, until the current goal
or the same900second deadline. A final pending literal WAIT must actually finish
before success. Completion after this passive tail is reported separately from
model stopping or efficiency. Native/inference errors are unscored interruptions.

## CPU freeze and one ROOT-owned execution

`scripts/run_dinner_v9_qwen_worker_v1.py --freeze-plan <fresh-plan.json>` accepts
`--repo`, `--out`, `--seed`, `--runtime`, `--assets`, `--model-root`,
`--portion-stance-plan`, and `--wash-stance-plan`. Freeze imports no native/model
runtime and reserves no seed. `source_paths(repo)` lists its small Python/config
closure; it rehashes no model weights. Use a fresh ROOT-inventoried seed, not a
seed copied from the reference or a prior pilot.

Existing external bindings, without new downloads or regeneration:

- Base assets: `external/dinner_assets_v1/manifest.json`, SHA
  `a1807445cf2e7ae844a43cbb52b0fb1856e667e877fada1eeb384acdce27b8b9`.
- Portion: `outputs/dinner_v8_portion_probe05/portion_stance_calibration.json`, SHA
  `30046413e3b461793f6df5e4cf5b1ee1b363b526905844a1577c31e92ac5d1b1`.
- Wash: `outputs/dinner_v9_wash_approach_probe19/wash_approach_calibration.json`, SHA
  `bbd9f64372db0bbfb35f70fdec8f92d41c134aad64f607455a9072e60bda0bdb`.
- Existing runtime: `outputs/pro6000_9502_initial_placement_v1/runtime_paths.json`.

ROOT's native child command is:

```text
<pinned-native3.9> scripts/run_dinner_v9_qwen_worker_v1.py
  --plan <exact-frozen-plan> --plan-sha <actual-sha> --execute
  --group-binding <exact-group-binding> --group-binding-sha <actual-sha>
  --parent-lock-fd <inherited-fd>
```

The group schema is `family_dinner_qwen27b_group_binding_v1`. The worker verifies
direct parent and server PID/start-tick/argv, pinned model/revision/GPU UUID,
loopback endpoint, inherited shared-lock inode and actual held kernel lock.
It starts no server, sends no process signals and never calls `LOCK_UN`.
The parent retains its descriptor until every owned child has exited.

`end_result.json` reports classification, completed response/model count, actual
dispatch count, current terminal, Environment closure, HTTP error/unreturned
request state and raw result/error. It does not overwrite reference evidence.
Full-video presentation identifies `QWEN27B MODEL EVALUATION`; viewer-only action
labels never enter the raw model images. Global native readiness stays false:
one successful reference did not cover every legal alternative motor branch.

Author checks:11new CPU bridge/privacy/clock/timeout/ACK/output-binding/closed-terminal tests; Python3.9AST syntax
and CLI help. The54nested native motion/geometry/placement functions are AST-equal
to320293e; controller/lifecycle hooks and a current cutting-board support guard
are new. Shared `blend_matrix` and humanoid `controller` functions used here are
AST-equal too. This is source scope evidence, not new native/forward validation.
