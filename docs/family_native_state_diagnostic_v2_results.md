# Family current-state diagnostic v2: actual results

**Providing privileged current native state still produced 0/3 task completions.**
The corrected diagnostic completed three episodes and **192 model calls**, each
ending at the declared 64-decision limit. All native exits were zero; these are
bounded task failures, not infrastructure failures. This condition is separate
from the image-based baseline. It is neither training nor evidence that vision,
planning or proactive collaboration has been isolated as the cause of failure.

The [unaltered summary](evidence/family_state_diagnostic_v2/summary.json) records
seeds **104610051–104610053**, zero successful tasks and zero optimizer steps.
The same frozen `Qwen/Qwen3.8-27B` checkpoint revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` ran on Pro6000 physical GPU0.
This report was written by CPU inspection of saved evidence; it launched no
native environment or model request.

## Conditions and observed counts

The baseline batch named **pilot v4** used public input **protocol v2**:
three same-state images, object/region identity labels, static public mission,
all 29 action strings and own recent execution feedback. The **diagnostic batch
v2** used **protocol v3**, retaining those inputs and additionally supplying
current native coordinates, tagged support and gripper ownership. These facts
can include occluded objects. They are privileged assistance, not vision-derived
captions. Selected human policy/future order, semantic bag membership, readiness
flags and recommended actions were excluded by the diagnostic contract.

| Authored human example | Baseline calls / WAIT / rejections | Privileged diagnostic calls / WAIT / rejections | Baseline success | Diagnostic success |
| --- | ---: | ---: | --- | --- |
| `private_priority_01` | 64 / 54 / 2 | 64 / 55 / 1 | false | false |
| `private_priority_02` | 64 / 57 / 5 | 64 / 55 / 7 | false | false |
| `private_priority_03` | 64 / 60 / 2 | 64 / 55 / 7 | false | false |
| Total | 192 / 171 / 9 | 192 / 165 / 15 | 0/3 | 0/3 |

All six episodes ended `DECISION_LIMIT`; both conditions had **zero invalid
action outputs**. Neither condition selected `RETURN_ITEM` or
`DELIVER_READY_BAG`. Counts are from the original
[baseline summary](evidence/family_qwen_pilot_v4/summary.json),
[baseline analysis](evidence/family_qwen_pilot_v4/descriptive_analysis_v1.json)
and [diagnostic analysis](evidence/family_state_diagnostic_v2/behavior_analysis_v1.json).
Different WAIT/rejection totals do not establish improved efficiency when every
episode remains incomplete at the same decision budget.

These are **384 evaluation calls across two conditions**, not 384 training
steps: six episodes × 64 calls, no SFT, RL or optimizer update. The earlier
[diagnostic v1 infrastructure attempt](evidence/family_state_diagnostic_v1_infrastructure/summary.json)
made zero model calls and is not added as another task failure. The successful
scripted native reference is also a separate result, not a model episode.

## What the diagnostic actually did

In example 01, eight supply operations succeeded. The human packed and finished
the backpack and suitcase, then worked on the toiletry bag. `snack_cup` and
`chocolate_bar` occupied the two supply positions; the raisin supply was rejected
once as full. The final **54 consecutive saved decisions were WAIT**, while the
same nonmatching items blocked the current toiletry work. Neither completed bag
was delivered. The raw [episode-01 result](evidence/family_state_diagnostic_v2/episode_1_private_priority_01/result.json)
records six committed items, two finished bags, zero deliveries and incomplete
progress.

Examples 02 and 03 supplied `reading_book` and `crayons` while the human's
current bag required different items. Further supplies were rejected seven
times per episode, all reported as `Input table is full`. Each chose WAIT 55
times and finished with zero committed items and zero finished/delivered bags.
Their longest unchanged blocked-queue WAIT sequences were **8 and 9 decisions**;
the corresponding baseline streaks were **15 and 58**. Example 01's diagnostic
streak was 54 versus baseline 53. These are sequences of saved decision
observations, not independent verification of every intervening physics frame.
See the raw [episode-02](evidence/family_state_diagnostic_v2/episode_2_private_priority_02/result.json)
and [episode-03](evidence/family_state_diagnostic_v2/episode_3_private_priority_03/result.json) results.

The analysis reports 54 WAIT choices per diagnostic episode while a human was
blocked and its privileged analysis found immediate help opportunities. That
opportunity set was **analysis only**, was not model input and is not exhaustive
or optimal-action GT. Supplying an item for a later bag can be reasonable
preparation; being outside the current bag is not automatically an error. The
observed problem is the sustained blocked queue and absence of return/delivery
recovery in these traces.

## Public-mechanics omission limits the interpretation

The executed v2/v3 neutral prompt did **not explicitly explain** two global
runtime rules: a supply reserves one of two item slots until packing or return,
and the person focuses on one bag, packs only its assigned items, then finishes
it before selecting another. Object support/coordinates alone do not state
those mechanics or supply the current human bag. The diagnostic helper
deliberately omitted active-bag/slot ledgers, private future policy and semantic
membership; it should not be described as giving the model complete task state.

Consequently, these results do not prove that the model cannot plan despite
fully specified rules, that visual grounding caused the baseline failure, or
that a particular collaboration reward would fix it. Omitted public mechanics,
current-human-focus inference, feedback memory and recovery planning remain
plausible contributing factors. Fresh seeds and three authored examples per
condition also do not establish a causal effect or held-out human generalization.

The prospective [public-mechanics protocol v4](../benchmark/scenarios/family_travel_packing_v2/inference_protocol_v4.json)
adds only the two global rule sentences. Its preserved authoring snapshot says
**`NOT_RUN`**; subsequent source binding and the separate bounded control launch
are described in the [public-mechanics audit](family_public_mechanics_audit.md).
It does not disclose the
selected/current/next bag, hidden priority, readiness or a suggested recovery.
Its actual result must be kept separate; this report does not predict an
improvement or present it as a completed control experiment.

## Evidence scope and preservation

The extracted evidence bundle's
[manifest](evidence/family_state_diagnostic_v2/evidence_manifest_v1.json)
contains **20 original-file SHA256 entries**. CPU inspection verified every
provided file against that manifest and cross-checked each episode's raw
result against the controller summary and descriptive-analysis counts.

- Original `summary.json`: SHA256 `22674149041bf20ce89332d46340463f9e2da9d2b363ebbf1895483d783978ca`.
- Original `behavior_analysis_v1.json`: SHA256 `8fab578d9b6861f6ced96786e7adfdff03f44cd35b155b2f6782b35df0cd1576`.

Original image/request/response/ACK traces and videos remain external under
`outputs/family_qwen27b_state_diagnostic_v2/`. Their hashes are referenced by
the descriptive analysis; this document's CPU review did not independently
redecode those videos or re-audit all raw requests. Raw result continuity
receipts explicitly do not certify per-pixel source-to-codec equality or
independently witnessed ACK truth. Existing baseline receipts, source freezes
and failed episodes are preserved unchanged. `native_ready=false` and the
scope of the one validated scripted primary reference remain unchanged.
