# Dinner: imitation completes the training condition, then fails to recover

> Historical exploratory experiment, outside the current benchmark and
> inference-only improvement scope. Do not attribute these learned-head
> outcomes to unmodified Qwen27B. See [current scope](research_scope.md).

The frozen-Qwen action head completed its policy01 native task in eight actual
neural queries. In the heldout authored policy03 example it ended at the same
64-choice limit, repeating rejected actions. Both were live closed-loop runs,
not replayed teacher labels. The [prospective plan](../configs/dinner_frozen_head_pilot_v1.plan.json)
was written before either evaluation.

| Actual outcome | Original generative Qwen, policy01 v3 | Trained head, policy01 | Trained head, policy03 |
| --- | --- | --- | --- |
| Native task success | 0/1 | 1/1 | 0/1 |
| Neural-policy queries | 64 | 8 | 64 |
| Ingredient deliveries completed | 3 | 3 | 3 |
| Robot setting deliveries completed | 0 | 4 | 1 |
| Same cooked pot delivered | No | Yes | No |
| WAIT choices | 60 | 0 | 0 |
| Rejected choices | 1 | 0 | 60 |
| Native elapsed time | 73.2 s, censored failure | 79.8 s, completed | 27.8 s, censored failure |
| Decoded full video frames | 763 | 829 | 309 |
| Execution/video checks | 8 PASS | 10 PASS | 10 PASS |

The head audits add the later private-policy binding check and an explicit
classifier/generation-accounting check to the primary v3 audit.

Policy01 had appeared in the sixteen-sample training set. The head chose the
three supplies, plate2, spoon1, spoon2, napkin1 and SERVE_POT, all with actual
successful completion ACKs. The human carried plate1, napkin2 and bread_side.
All eight required current dining supports were verified and the same cooking
pot was carried by Spot. This establishes a small working imitation PoC.

Policy03 had been excluded from training. After three supplies and one plate2
delivery succeeded, the head requested spoon1, which the human had handled.
That request was rejected. It then requested the already-delivered plate2
another 59 times, all rejected. It never recovered, attempted the remaining
settings, or waited for the human to finish cooking. The final dining objects
were plate2 and the human-delivered spoon1; cooking was not ready.

## Interpretation and limits

The observed phase-transition failure can change under a learned action
policy: one training-condition example now reaches table setting and serving.
That is not robust cooperation. The other example exposes persistent failure
after an unexpected ownership/location outcome. These are output and native
execution observations, not access to the model's internal reasoning.

The [training](dinner_frozen_head_sft_v1.md) was tiny: sixteen samples, eight
supported action classes, no WAIT labels and no failed-action recovery labels.
The heldout teacher needed 26 WAIT choices. These coverage gaps plausibly
contribute to the result; the experiment does not isolate their separate
effects. Teacher-label agreement is not unique optimal-action GT. A different
helpful sequence could succeed.

This also changes the output architecture from language generation to a
supervised MLP over frozen VLM features, so it is not an isolated causal test
of SFT alone. The task, human policies, three v3 model images, twelve static
actions, latest eight ACKs, skill implementation, one-second WAIT and public
64-choice/500-native-second limits stay fixed. There is no teacher fallback,
dynamic action mask, future human plan or progress GT in the actor input.
Failed elapsed time is censored and cannot be interpreted as a speedup.

The next learning question is recovery after rejection and choosing necessary
WAIT. These examples motivate that question without establishing a general
benchmark success rate, new research novelty or an RL result.

## Recorded execution

Outputs are `outputs/dinner_frozen_head_human01_pilot_v1` (fresh seed104650001)
and `outputs/dinner_frozen_head_human03_pilot_v1` (fresh seed104650002).
Each parent held the shared physical-GPU0 kernel flock through owned server
and native worker closure. All six owned PIDs were checked absent and both
final cleanup receipts had no errors. The last owner record was RELEASED.

The actor performs one frozen-backbone feature forward and one MLP prediction
per query, with **zero generated tokens**. The evaluation has zero optimizer
updates. The preceding head training has 100 updates; the backbone and RL
optimizer counts remain zero. Records, actual logits/token bindings, native
outcomes and the one-time descriptive analysis are preserved in
[the original evidence bundle](evidence/dinner_frozen_head_pilot_v1/actual).

The whole local movies are
`build/dinner-reference/frozen-head-v1/head_human01_actual.mp4` and
`head_human03_actual.mp4`. They are labelled as the learned frozen-head actor,
not scripted references or generative-Qwen runs.

Dinner now has four generative-Qwen episodes (256 decisions) and two head-policy
episodes (72 queries). The three successful scripted-teacher episodes (50
choices), twelve saved-frame diagnostic questions and fifty training-feature
forwards are separate counts.
