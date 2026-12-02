# Dinner full112: actual Qwen27B episode, numeric binding V2

The latest full112 Dinner workflow received **64 actual Qwen27B responses**.
The episode then stopped with `UNSCORED_RUNTIME_INTERRUPTION` during the human's
second-bowl transport. It is excluded from task success/failure scoring.

This is one development episode, not a success-rate estimate. The complete
[scripted full112 reference](dinner_human_motion_v9_full_reference.md) remains a
separate feasible trace; it is not a matched-seed optimum or a speed baseline.

Exact execution source is preserved by the archived tag[run-family-dinner-qwen27b-20261203-v1](https://github.com/bviz6542/household-state-bench/tree/run-family-dinner-qwen27b-20261203-v1), including source00065ef and its earlier Family77a1435 ancestor. Machine-specific frozen plans in the evidence are historical records, not instructions to replay consumed seeds.

## Fixed setup

- Model: `Qwen/Qwen3.8-27B`, revision
  `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`; frozen BF16, no training.
- Task: V8 five-ingredient dinner, V9 natural human motions and the original
  full112 assets/calibrations; private policy `private_dinner_priority_03`.
- Input: the same current bird/human/robot images, static public mission and
  17-action catalog, and the actual last eight completed robot ACKs. Human future
  actions, private policy/claim ledgers and evaluator goal data are not added to input.
- Greedy generation, at most192 output tokens, `thinking=false`, no hardmask or
  output repair; 64choices and900 native seconds. Inference pauses native time.
- Fresh seed `115700002`. V2 only normalizes supplied NumPy public coordinates
  to builtin floats; it does not change world positions, motions or timings. The
  [Native3.9 no-Env type proof](evidence/dinner_latest_qwen27b_v2/control/native39_public_coordinate_typeproof_v1.json)
  verifies unchanged numeric values. The earlier zero-response V1 error and its
  consumed seed remain preserved; this episode does not replace that record.

Exact [task plan](evidence/dinner_latest_qwen27b_v2/control/dinner_plan_v2.json),
[group plan](evidence/dinner_latest_qwen27b_v2/control/group_plan_v2.json) and
[public protocol](evidence/dinner_latest_qwen27b_v2/raw/public_protocol.json) are
in the selected evidence snapshot.

## Observed robot behavior

| Actual outputs | Count |
| --- | ---: |
| `WAIT` |35|
| `SUPPLY_INGREDIENT` |19|
| `PLACE_SETTING` |10|
| Total completed responses/decisions/ACKs |64 each|

All64 outputs were exact catalog commands. Their actual feedback was six
`SUCCESS`, 23`REJECTED_PRECONDITION`, and35`WAIT_COMPLETED`. The six positive
macro ACKs were delivery of `tomato_a`, `potato`, `carrot`, `onion`, `plate_1`,
and `plate_2`; no robot bowl delivery or used-tool clearing command was generated.
A WAIT ACK confirms elapsed time, not completion of a household subgoal.

The saved requests show ten decisions that repeat the same command while an
earlier rejection of that command is still inside the actual own-eight window,
and are rejected again. For example, decision5 at31.600native seconds repeats
`SUPPLY_INGREDIENT tomato_b` after a visible macro-source rejection; decision23
at88.296seconds repeats `PLACE_SETTING plate_1` after the same kind of rejection.
See [feedback examples](evidence/dinner_latest_qwen27b_v2/analysis/feedback_patterns_v2.json).
There are **zero** examples here of a command being rejected while a prior
`SUCCESS` for that same command is still visible in own-eight feedback. Do not
describe this episode as ignoring a visible successful completion.

The repeated rejections support a narrow behavioral observation: the chosen
command did not adapt to recent rejection feedback. They do not isolate faulty
visual grounding, hidden-claim observability, memory, or internal reasoning as
the cause. This was not a controlled feedback or counterfactual-action test.

## Model decisions and the later interruption are different phases

| Boundary | Native seconds | Meaning |
| --- | ---: | --- |
| Last actual model input, decision63 |117.496|Last new three-view observation given to Qwen|
| Separately logged passive tail begins |118.496|No more robot queries or newly chosen robot actions|
| Last saved native frame, tick6785 |678.496|Runtime interruption; below the900-second horizon|

During the passive tail the unchanged human policy/environment continued. The
last saved progress snapshot at675seconds records all five ingredients added,
seven settings and the first soup bowl at the dining table, and a pending human
transport of `soup_bowl_2`. This is a **pre-error workflow snapshot**, not a fresh
current-terminal or full physical-support audit.

The [inner traceback](evidence/dinner_latest_qwen27b_v2/raw/runtime_inner_traceback_v2.txt)
shows the human completing pickup recovery for the second bowl, then entering
`carry_after_native_pickup` → `destination_route` before a carry route could be
created. The bounded placement selector produced zero candidates and raised
`No bounded free tabletop position passed native placement approach`. The
[placement record](evidence/dinner_latest_qwen27b_v2/raw/dining_placement_failure_v9.json)
is a failure of the available bounded placement branch; it is not a proof that
no physically possible placement exists anywhere on the table.

This is neither a900-second timeout nor a Qwen task-failure score. In particular,
the later scene is not another model observation, so it cannot establish that
Qwen saw completed cooking and refused later cleanup.

The raw [end record](evidence/dinner_latest_qwen27b_v2/raw/end_result.json) is copied
unchanged. Its `model_budget_exhausted:false` is the interrupted result-null
fallback, not evidence that fewer than64 choices occurred. The actual64 complete
response/decision/ACK records and the explicit passive-tail event determine the
choice accounting. Environment closure, absent owned server/native PIDs and a
healthy HTTP boundary are recorded; the task terminal was not verified.

## Video and evidence scope

The original uncut `dinner_qwen.mp4` has6786frames at10fps (678.6presentation
seconds) and passed the existing complete CPU decode. Native678.496seconds and
encoded678.6seconds are different clocks. The video still contains a historical
`SCRIPTED REFERENCE` viewer suffix alongside its QWEN27B label; this is an actual
model episode, and the source movie has not been relabeled or edited. Its exact
SHA, original PC/server locations and media receipt are in
[summary.json](evidence/dinner_latest_qwen27b_v2/summary.json).

The428,823,488-byte archive contains1526payload files and196fixed pins. Existing
transport checks passed ZIP CRC and all manifest SHA-256 values. Existing
[wire/clock analysis](evidence/dinner_latest_qwen27b_v2/analysis/saved_wire_and_clock_analysis_v1.json)
links64 requests/responses, the public17-action prompt and own-eight feedback,
three actual PNG byte identities, saved suffix lists, own ACKs and recorded
clocks. This does not independently recompute model forward/argmax, image encoder,
native physics or a terminal goal proof. No hidden thinking trace is inferred
from command-only, non-thinking responses.

The [selected-file manifest](evidence/dinner_latest_qwen27b_v2/manifest.json) records
byte-exact copies of small raw/control/analysis/verification records. Full image
requests, movies, meshes and weights stay outside Git in the retained PC/server
archive. This documentation step did not rerun inference, Habitat, media decode
or the completed audits.
This episode does not promote global `native_ready` or validate all legal
human/robot branches.
