> Historical preparation notes for the original comparison. For the guarded December 21 run, see the [pilot operators](../benchmark/evaluation/pilot_20261221/operators/README.md).

# H3-only original Kimi model arm

This is an external operator extension, not a task/scene/skill change. Existing
four Kimi attempts and their namespaces remain immutable. Run no model or Native
episode until the coordinator has finished the actual qualified H3 reference,
source/media review and original Qwen H3 episode with all owned processes absent.

The old generic operator has no H3 branch. The extension adds an explicit
`hygiene` branch that reuses the exact frozen checkout's H3 validator, world,
garment capture, `EveningCareH3QwenDriver` and terminal classification. The legacy
Qwen class/profile/kind strings select unchanged native behavior; actual model
identity is original Kimi, with the existing explicit transport binding. No
H2 worker, public prompt/footer, action parser or human scheduler is substituted.

## Coordinator CPU preparation after Qwen closure

Unpack the operator bundle into a new immutable directory, retaining `scripts/`
and `src/household_state_bench/`. Independently review these new operator files.
With CUDA hidden, run the seven focused CPU tests on Native3.9 if available:

```text
CUDA_VISIBLE_DEVICES='' NATIVE39 -B OP/scripts/test_kimi_h3_cpu_v1.py --repo ACTUAL_H3_REPO --operator-root OP
```

Then run, with concrete paths from the actually closed Qwen group:

```text
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B OP/scripts/prepare_kimi_h3_matched_v1.py
  --baseline-group-plan ACTUAL_QWEN_H3_GROUP_PLAN
  --operator-root OP --run-id kimi_h3_matched_20261204_v1 --port 19271
```

The wrapped example is one command; argument names and values remain separate.
The preparer refuses missing/unscored Qwen results, H2, changed source, live
Qwen parent/server/native, altered64choice/192token/12wait-tick controls, or an
existing output/ledger. It derives the SAME actual Qwen world seed, public
observation condition, source/asset/policy/bed/garment controls and budgets.
Only output/records/endpoint/group-plan metadata changes. No seed is reserved.

Review generated `CPU_preparation.json`, `hygiene_plan.json`, `batch_plan.json`.
Native3.9 full file/qualification validation runs before Env creation in the
worker. The actual initial Qwen/Kimi3PNG/public-request equivalence still needs
checking from the resulting Kimi first request; CPU tests are not that proof.

## Manual execution boundary

Only the designated coordinator launches the exact prepared command once, after
a fresh canonical physicalGPU0 admission. The parent retains the kernel flock
across its original Kimi server and one Native worker. The receipt emits separate
`--wait-seconds`, `0` argv fields; busy means stop,
not another retry. The child additionally proves its actual direct parent's
same inherited lock FD and pinned H3-only plan. It uses a NEW matched-model-arm
ledger; the consumed Qwen/global seed ledger is never overwritten.

Native task current-state unknowns and runtime errors stay unscored, not false
task failures. Garment QA and world closure are both checked, including failures
during initialization. The existing unsupported garment-fit/renderability limits
stay unchanged. Original Kimi weights only, no footer, training or output repair.

Local preparation result: seven focused CPU contracts passed, no Torch/Habitat
import, no model/Env/GPU/network execution. Actual frozen H3 plan and Native3.9
file gate remain pending until Qwen closure. Old four operators/records on server
have not been edited, transferred, executed or rerun by this preparation.
