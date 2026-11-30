# First actual Qwen family-travel pilot

Frozen `Qwen/Qwen3.8-27B` performed **192 actual three-image model calls** on
Pro6000 physical GPU0. All three authored-human-policy episodes ended at the
declared 64-decision limit without completing the task. This is **0/3 in a small
pilot**, not an estimate of general benchmark performance or unseen-human generalization.
There was no training, output repair, oracle rescue or runtime infrastructure failure.

| Private human example | Model calls | WAIT choices | Precondition rejections | Invalid text | Task status |
| --- | ---: | ---: | ---: | ---: | --- |
| `private_priority_01` | 64 | 54 | 2 | 0 | `DECISION_LIMIT` |
| `private_priority_02` | 64 | 57 | 5 | 0 | `DECISION_LIMIT` |
| `private_priority_03` | 64 | 60 | 2 | 0 | `DECISION_LIMIT` |

The [unaltered controller summary](evidence/family_qwen_pilot_v4/summary.json)
records all three native exit codes as zero, followed by owned model-server cleanup.
Native simulation was paused during inference. Episode wall times were approximately
392, 287 and 284 seconds, including approximately 128, 145 and 146 seconds of
HTTP inference respectively. Failed episodes' native stop times are censored
by the decision budget; they are not successful completion times.

## Observed failure

In example 01, eight supplies succeeded: book, crayons, game, hat, towel, sneaker,
snack cup and chocolate. The person had finished the backpack and suitcase,
then selected the toiletry bag. The two snack items occupied the two input
positions. A further raisin supply was rejected twice as the input table was full.
The model then selected 53 consecutive WAIT actions while the same incompatible
snack queue remained and the person waited for toiletry items.

The other two examples supplied book and crayons while the person was preparing
a different bag. They also remained blocked by the two nonmatching items.
Observed longest unchanged-queue WAIT streaks were 15 and 58 choices respectively.
No episode selected `RETURN_ITEM` to free the input positions. Example 01 also
left its two completed bags undelivered. An initially useful supply for a later
bag is not automatically an error; the diagnostic here is the sustained blocked
state and failure to recover, not a unique optimal action label.

The [descriptive analysis](evidence/family_qwen_pilot_v4/descriptive_analysis_v1.json)
links source hashes, actual response/ACK counts, private current-state diagnostics
and missing-evidence checks. Private opportunity sets were **never model input**
and are not exhaustive or optimal-action GT. Six CPU tests check the analysis
logic separately from actual simulator evidence.

This establishes an observable ordering/recovery failure. It does not yet tell
whether the cause is visual localization, current human-state inference,
short execution-feedback memory or action planning. A separately declared
current-state-assistance diagnostic should isolate these before reward learning
or a claim about proactive reasoning. Keep the same checkpoint, three views,
action grammar, native timing and private policies when changing assistance.

## Frozen interface and evidence

The run used public input protocol v2: bird/human/robot images, identity labels
and three fixed region names on bird, the static mission and all 29 actions,
plus the last eight own action ACKs. It hid private policy ID/future order,
semantic packed counts and oracle recommendations. Decoding was greedy with
thinking disabled, maximum 192 generated tokens, at most 1,048,576 pixels per image.

The checkpoint revision was `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
Its 32 files / 18 weight shards / 55,586,114,863 bytes were verified before loading.
The actual working runtime was the existing Python 3.12.13 environment with
Torch 2.7.1+cu128 and Transformers 5.5.4; the new separate installation was not
substituted during the run. GPU model loading took 6.76 seconds; all parameters
were frozen BF16 on CUDA0 and optimizer steps remained zero. Exact config,
source pins and model startup are preserved beside the analysis.

The complete example-01 movie is external at
`outputs/family_qwen27b_pilot_v4/episode_1_private_priority_01/qwen_evaluation.mp4`.
The local [full-decode receipt](evidence/family_qwen_pilot_v4/episode_1_video_decode.json)
verifies 2,071 encoded frames against 2,071 metadata rows: tick0 through tick2050
plus 20 explicit final-hold frames at 10 FPS. It is an uncut **failed model
episode**, distinct from the successful scripted reference. Full videos and
raw request/image/response/ACK records remain outside Git.

The prior `family_qwen27b_pilot_v3` attempt loaded the model but made zero
evaluation requests because the controller captured an empty argv before exec.
It is preserved as an infrastructure attempt, not added to the three task failures.
The controller was fixed to verify two matching post-exec argv observations;
the precisely reverified owned old server was cleaned up before v4 started.
