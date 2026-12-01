# Dinner: a small frozen-Qwen imitation prototype

> Historical exploratory experiment, outside the current benchmark and
> inference-only improvement scope. These are learned-head results, not the
> behavior of the unmodified Qwen27B. See [current scope](research_scope.md).

Three real native scripted-teacher episodes completed before training. Each
uses the same v3 observations, twelve actions, 64-choice/500-native-second
budgets, one-second WAIT, cameras, skills and human FSM as the neural pilots.
The teacher chooses from current workflow opportunities; labels are saved
separately from the public images, mission and latest-eight-own-ACK input.
There are no model requests in teacher collection.

| Teacher policy | Completed native goal | Choices | WAIT choices | Native time | Use |
| --- | --- | --- | --- | --- | --- |
| 01 | Yes | 8 | 0 | 79.8 s | Train |
| 02 | Yes | 8 | 0 | 79.8 s | Train |
| 03 | Yes | 34 | 26 | 105.296 s | Reference only; excluded from training |

The third human's alternating schedule creates a real interval in which the
teacher must wait before serving the cooked pot. WAIT is therefore a necessary
action in this task. The original robot's repeated WAIT cannot be addressed
simply by penalizing every wait choice.

## Actual feature extraction and training

The existing BF16 Qwen checkpoint stayed frozen. Fifty actual three-image
prompt forwards produced 5120-dimensional features from the final prompt token;
there was no text generation or synthetic feature fallback. The separate API
smoke had already verified this actual forward on one saved input.

A 5120→256→12 GELU MLP, with **1,314,060 parameters**, trained on only the sixteen
policy01/02 samples. Fixed settings were 100 epochs, batch size32, AdamW
learning rate0.001 and seed17. This produced **100 head optimizer updates** and
zero backbone optimizer updates. No RL was performed and no heldout checkpoint
or hyperparameter selection occurred.

Final training teacher-label agreement was 16/16. The excluded policy03's
teacher-label agreement was 4/34 (11.76%). These are labels for one teacher's
choices, not unique optimal actions or closed-loop task-success scores. A
different action order could still help the human.

The tiny training set contains eight distinct actions and no WAIT examples.
`PLACE_SETTING plate_1`, `PLACE_SETTING napkin_2`, `PLACE_SETTING bread_side`
and `WAIT` are unsupported training classes. They remain in the same twelve-
action actor catalog, without a feasibility mask. This is a deliberately
limited first imitation PoC, not evidence of robust cooperation or perception.

## Separate closed-loop evaluation

The [prospective plan](../configs/dinner_frozen_head_pilot_v1.plan.json) fixes
one training-condition positive control (policy01) and one heldout authored
example (policy03). Each actor receives only the original public v3 input.
The frozen backbone and frozen trained head select the unmasked argmax; the
teacher, evaluator and human future are unavailable. No generation tokens or
optimizer steps occur during evaluation. Actual task outcomes must come from
these live native episodes; the training numbers above cannot substitute for
them. The [completed live outcomes](dinner_frozen_head_pilot_v1_results.md) are
now one training-condition success and one heldout authored-example failure.

Pro outputs are `outputs/dinner_teacher_and_head_v1`,
`outputs/dinner_frozen_head_human01_pilot_v1` and
`outputs/dinner_frozen_head_human03_pilot_v1`. Original training metrics,
feature metadata, dataset split and native teacher receipts are preserved in
[the evidence bundle](evidence/dinner_frozen_head_sft_v1/actual). Model weights,
teacher PNGs and videos remain external. Collection, extraction and training
children exited before the evaluation source was deployed.
