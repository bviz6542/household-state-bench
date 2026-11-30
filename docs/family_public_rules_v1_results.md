# Family public-rules control v1: actual results

**Explicitly adding the two public task rules still produced 0/3 completions.**
The control completed three episodes and **192 model calls**. Each exhausted
the 64-decision budget with `success=false`; all native exit codes were zero
and the controller reported no infrastructure error. This is a bounded
three-example result, not a benchmark score, causal improvement or
unseen-human generalization result. No training occurred.

The [original summary](evidence/family_public_rules_v1_results/summary.json)
records seeds **104610061–104610063**, zero optimizer steps and zero successes.
The [raw results](evidence/family_public_rules_v1_results/episode_1_private_priority_01/result.json)
identify `identity_captioned`, public protocol **v4**, and no privileged
observation assistance. The run used the same frozen Qwen27B checkpoint revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` on Pro6000 physical GPU0.
This report is CPU inspection of saved outputs; it launched no model or native run.

## What changed, and the three observed conditions

The public-rules control retains the image baseline's three images, ID/region
labels, complete 29-action grammar, feedback window, native action/timing rules
and authored human policies. The declared controlled input change is two
global sentences: supplied items occupy one of two slots until packed or
returned, and the human works on one bag at a time, packing only that bag's
items before finishing it. These are shared task mechanics, not a selected
human policy, current/next bag, future order or action recommendation.
The [actual initial prompt](evidence/family_public_rules_v1_launch/episode_1_private_priority_01/decisions/0000/prompt.txt)
preserves those rules. Each condition uses fresh seeded native rollouts rather
than an offline identical-image replay; seed changes alone do not establish
that corresponding images differ.

| Evaluated condition | Public input protocol | Calls | WAIT choices | Precondition rejections | Invalid text | Success |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Image baseline, batch named `pilot_v4` | v2, identity-captioned images | 192 | 171 | 9 | 0 | 0/3 |
| Current-state diagnostic, batch v2 | v3, images plus privileged native current facts | 192 | 165 | 15 | 0 | 0/3 |
| Public-rules control, batch v1 | v4, identity-captioned images plus two global rules | 192 | 169 | 16 | 0 | 0/3 |

The baseline batch name **v4** and public input protocol **v4** are different
version identifiers. The privileged diagnostic is also a separate condition;
its native state assistance must not be described as image-derived captioning.
Counts are linked in the [baseline summary](evidence/family_qwen_pilot_v4/summary.json),
[diagnostic summary](evidence/family_state_diagnostic_v2/summary.json) and
[public-rules analysis](evidence/family_public_rules_v1_results/behavior_analysis_v1.json).

Across these three completed batches there were **576 evaluation calls and
nine failed task episodes**, with **zero optimizer/training steps**. Calls are
inference decisions, not SFT/RL updates. Earlier zero-call infrastructure
attempts and the successful scripted reference are separate records.
WAIT/rejection count differences do not establish better efficiency or recovery:
all nine tasks stopped incomplete at the decision limit.

## Public-rules episode details

| Authored human example | Calls | WAIT | Rejected actions | Completed bags | Delivered bags | Outcome |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `private_priority_01` | 64 | 60 | 1 | backpack | none | `DECISION_LIMIT` |
| `private_priority_02` | 64 | 55 | 7 | none | none | `DECISION_LIMIT` |
| `private_priority_03` | 64 | 54 | 8 | none | none | `DECISION_LIMIT` |

The first episode successfully supplied the book, crayons and handheld game.
It then attempted `DELIVER_READY_BAG backpack` at decision **6**, tick **507**,
before the release precondition was satisfied. The actual feedback was
`Only released completed bags can be delivered`. The final **57 consecutive
decisions were WAIT**, indices 7–63, with the last observation at tick1077.
The backpack subsequently finished but was never delivered.

At that final saved decision, private analysis recorded the human waiting on
the suitcase and **both input slots empty**. The raw final result records three
committed backpack items, one finished bag, zero deliveries and an incomplete
task. Thus **a full input queue is not an explanation for every observed failure**.
The trace also contains failure to resume useful supply/delivery after an early
delivery rejection. This describes behavior, not a demonstrated internal cause
or a unique correct next action.

In examples 02 and 03, `reading_book` and `crayons` occupied the two input slots
while the human worked on a different bag. Further supplies were rejected as
`Input table is full` seven and eight times respectively. Both ended with zero
committed items and zero finished bags. The longest same-queue blocked WAIT
sequences were 14 and 9 saved decisions. See the
[episode-02 result](evidence/family_public_rules_v1_results/episode_2_private_priority_02/result.json)
and [episode-03 result](evidence/family_public_rules_v1_results/episode_3_private_priority_03/result.json).

No public-rules episode chose `RETURN_ITEM`. Across the whole batch there was
one delivery attempt, the rejected backpack action; no delivery succeeded.
The descriptive analysis's private opportunity sets were not model input and
are non-exhaustive diagnostics, not optimal-action or future-human GT.
Supplying future-use items is not automatically wrong; sustained blockage or
inaction without observed recovery is the narrower finding.

## Interpretation and next inspection

The two public rules remove a known omission from the earlier prompt, but
their addition alone did not make these examples succeed. This does not prove
the model understood or retained the rules, nor isolate perception, current
human-focus inference, feedback memory or planning as the cause. Three authored
examples per condition, fresh seeds and incomplete decision-capped episodes
do not support a causal or generalization claim. End times are censored failure
times, not successful completion times.

The [selected-frame observation probe](family_observation_probe_plan.md) remains
**a prospective, unrun plan**: six fixed decision-63 slots from baseline and
public-rules episodes, asking only four current-state questions about bag
location at the packing/ready tables, loose packing-table items and the
human-held object. It has no executed runner/model calls yet. It must bind the
original three model images and pre-query event/ACK boundary, freeze uncertain
visual annotations and avoid private future policy or next-action advice.
Correct answers when explicitly asked would not prove spontaneous tracking in
the original policy; wrong/uncertain answers would not establish a general
visual deficit. Missing/ambiguous cases must not be invented or scored as
independent task failures.

The separately prepared dinner meal-visual CPU helper is not part of any result
in this report. This control changed no dinner assets, native motion or reward.

## Immutable evidence

The [result manifest](evidence/family_public_rules_v1_results/result_evidence_manifest_v1.json)
pins original summary/analysis, raw episode results, cleanup and execution
freezes. The original result archive was read without rewriting its contents.
The descriptive analysis references external response/ACK traces by hash;
this CPU report did not re-run inference or independently decode every video.

- `summary.json`: SHA256 `26efca718c7e69dfa3c0c9952298f8e97a36274b0ac9a3e4a3783142f9851b3a`.
- `behavior_analysis_v1.json`: SHA256 `4316f41fddc9d800b83f5e84c1ff235b654f991439f7784e92878cfc27328c73`.

Source prompts, earlier baseline/diagnostic receipts, rejected attempts and
source freezes remain unchanged. Full request/image/response/ACK records and
videos remain external under `outputs/family_qwen27b_public_rules_v1/`.
The one validated scripted primary native reference and `native_ready=false`
remain separate from these model failures.
