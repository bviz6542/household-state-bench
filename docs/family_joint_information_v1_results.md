# Family joint-information control v1: actual results

**Adding both public mechanics and privileged current native state still
produced 0/3 task completions.** All three episodes made 64 model calls and
ended at `DECISION_LIMIT`, with no infrastructure error. The first episode
packed six items and delivered two completed bags; the other two packed no
items. This is partial progress within failed, bounded episodes, not successful
completion of the four-bag task.

The [unaltered summary](evidence/family_joint_information_v1_results/summary.json)
records seeds **104610071–104610073**, 192 calls, zero successes and zero
optimizer steps. The same frozen `Qwen/Qwen3.8-27B` checkpoint revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` ran on Pro6000 physical GPU0.
This report is CPU inspection of saved results; it launched no model request.

## Four completed information conditions

The cells share the family task, object assignments, three-view/identity/region
image contract, 29-action grammar, own recent action feedback, native skill
mechanics and three authored human-policy examples. Each cell used fresh seeds
and new native rollouts. Different robot actions can change subsequent states;
this is not an identical-image replay or a statistically powered factorial.

| Input condition | Two public mechanics rules | Privileged current native facts | Calls | WAIT choices | Precondition rejections | Invalid text | Task success |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Image baseline, protocol v2; batch `pilot_v4` | No | No | 192 | 171 | 9 | 0 | 0/3 |
| Current-state diagnostic, protocol v3; batch v2 | No | Yes | 192 | 165 | 15 | 0 | 0/3 |
| Public-rules control, protocol v4; batch v1 | Yes | No | 192 | 169 | 16 | 0 | 0/3 |
| Joint-information control, protocol v5; batch v1 | Yes | Yes | 192 | 156 | 22 | 0 | 0/3 |

Counts were checked against the original [baseline](evidence/family_qwen_pilot_v4/summary.json),
[state diagnostic](evidence/family_state_diagnostic_v2/summary.json),
[public-rules](evidence/family_public_rules_v1_results/summary.json) and
[joint-control](evidence/family_joint_information_v1_results/summary.json)
summaries. Batch **pilot_v4** is distinct from public input **protocol v4**.
All twelve episodes ended incomplete at the same 64-decision budget. Fewer
WAIT choices accompanied more rejected actions in the joint condition; these
counts alone do not demonstrate better collaboration efficiency.

Across the four cells there were **768 task-policy decisions and twelve
bounded failed task episodes**, with no SFT, RL or optimizer update. The
[six selected-frame state-probe queries](family_observation_probe_v1_results.md)
are separate requests, not task episodes or part of those 768 decisions.
Earlier zero-call infrastructure attempts and the successful scripted native
reference are also separate records.

## What information the joint control supplied

Protocol v5 combines v4's two global rules with v3's native-state diagnostic.
The rules explain that supplying reserves one of two item slots until packing
or return, and that the human packs only the current bag's assigned items and
finishes that bag before selecting another. They do not recommend an action
in a particular state.

The diagnostic text supplies current native coordinates, support tags and
actual gripper ownership. It can expose occluded current objects and is
explicitly **privileged state assistance, not vision-derived captioning**.
It does not provide the selected human policy, future order, active-bag/slot
ledger, semantic packed contents, packed counts, readiness flags or a GT action.
It should not be described as complete task-state access. The
[execution freeze](evidence/family_joint_information_v1_results/episode_1_private_priority_01/qwen_execution_freeze.json)
records protocol v5, the privileged-assistance label, all three image views,
the full static candidate grammar and no private policy in model input.

## Joint-control episode details

| Authored human example | Calls | WAIT | Rejections | Committed items | Finished bags | Delivered bags | Outcome |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `private_priority_01` | 64 | 48 | 6 | 6/12 | backpack, suitcase | backpack, suitcase | `DECISION_LIMIT` |
| `private_priority_02` | 64 | 54 | 8 | 0/12 | none | none | `DECISION_LIMIT` |
| `private_priority_03` | 64 | 54 | 8 | 0/12 | none | none | `DECISION_LIMIT` |

In example 01, the model selected 13 supplies, three delivery actions and
48 WAIT actions. The raw [result](evidence/family_joint_information_v1_results/episode_1_private_priority_01/result.json)
confirms six committed items and **two actually delivered bags**. Three
delivery choices must not be counted as three successful deliveries. This is
the first of these four cells to record any delivered bag, but the remaining
two bags were unfinished and the overall task still failed.

The saved [descriptive analysis](evidence/family_joint_information_v1_results/behavior_analysis_v1.json)
records five `Input table is full` rejections and one `Object already claimed
or held` rejection in example 01. Its private analysis observed the human
working on the toiletry bag while `snack_cup` and `chocolate_bar` occupied the
two input slots. There were 38 WAIT choices with that blocked, nonmatching
queue. The longest unchanged-queue WAIT sequence was eight saved decisions;
repeated supply attempts interrupted the WAIT sequence without clearing the
queue. A shorter uninterrupted WAIT streak therefore does not itself mean
recovery.

Examples [02](evidence/family_joint_information_v1_results/episode_2_private_priority_02/result.json)
and [03](evidence/family_joint_information_v1_results/episode_3_private_priority_03/result.json)
each successfully supplied only `reading_book` and `crayons`, then made eight
supplies rejected as full and 54 WAIT choices. The private analysis recorded
the human working on the suitcase in 02 and the toiletry bag in 03; neither
required those two items. Both ended with zero committed items, finished bags
or deliveries. No joint-control episode selected `RETURN_ITEM`.

These private queue/opportunity diagnostics were analysis only, not model
input or exhaustive optimal-action GT. Supplying future-use items can be
reasonable preparation. The narrower observed failure is sustained blockage
without return/recovery, despite explicit global mechanics and extra current
native facts in this condition.

## Interpretation and evidence limits

The combined assistance was insufficient to complete these three examples.
It produced some delivery progress in example 01 while leaving the other two
blocked at the initial supply stage. This does not establish that the model
understood the rules, tracked the current human focus, or failed for one
isolated reason. Feedback retention, interpretation of the supplied state and
action planning remain unresolved. It does not demonstrate a visual gain,
proactive-reasoning deficit in general, reward-learning benefit or unseen-human
generalization.

The four cells use three authored human priorities with fresh seeds and can
follow different trajectories. No causal effect, statistical improvement or
general benchmark score is claimed. Native stop times are censored failure
times, not completion times; HTTP inference paused native simulation and has
separate wall-time accounting. No successful-completion timing comparison is
reported.

All **18 original files** in the
[result evidence manifest](evidence/family_joint_information_v1_results/result_evidence_manifest_v1.json)
were SHA256-verified during this CPU review. Per-episode raw results were
cross-checked against controller summary and analysis response/WAIT/rejection
counts. The analysis had no read errors or missing metric files and classified
all three as completed task failures, with zero infrastructure errors.

- Original `summary.json`: SHA256 `61f9e6be5baf98f2538fdf0032a032817c118fb3f370ae44bb4a3c82845b7968`.
- Original `behavior_analysis_v1.json`: SHA256 `e5d71c8d8cffc1220c246b4e7432bacf89a8b21695547508aa869c8c7325df74`.

Raw image/request/response/ACK traces and videos remain external under
`outputs/family_qwen27b_rules_state_diagnostic_v1/`; the analysis references
their source hashes. This report did not independently re-decode the videos or
re-audit every raw ACK. The raw continuity receipts explicitly do not certify
per-pixel capture fidelity or independently witnessed ACK truth. Earlier
protocol authoring snapshots, source freezes, failed episodes and reports are
preserved. This result does not change `native_ready=false` or the separate
scope of the validated scripted reference.
