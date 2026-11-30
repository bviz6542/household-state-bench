# Selected-frame observation probe v1

The frozen Qwen27B returned **six responses to six observation queries**, with
zero inference errors. **Strict JSON-schema acceptance was 0/6:** every response
wrapped its answer in a Markdown `json` code fence, which the unchanged strict
parser rejected. No fence removal, output repair, retry or replacement query was
performed. This is a format result, **not 0/6 observation accuracy**. The
[original summary](evidence/family_observation_probe_v1/summary.json) records all
six responses, six format errors and no task-performance scoring.

These six current-state queries are separate from the **576 native task-action
decisions** in the preceding baseline, native-state diagnostic and public-rules
batches (192 each). They do not add six task trials or change those outcomes.
The source task summaries are the [baseline](evidence/family_qwen_pilot_v4/summary.json),
[native-state diagnostic](evidence/family_state_diagnostic_v2/summary.json) and
[public-rules control](evidence/family_public_rules_v1_results/summary.json).

## Inputs and reference limits

The [predeclared plan](../configs/family_observation_probe_v1.plan.json) selects
decision 63 from each of three baseline and three public-rules episodes. All
six slots were eligible; none was replaced or skipped. Each query retained the
exact original selected bird/human/robot PNG bytes and that original request's
last up-to-eight robot ACKs. The shared static context contained only the five
declared public fields from protocol v4. Action-selection instructions were
replaced by four fixed current-state questions: bags on the pack table, bags
on the ready table, visible loose items on the pack table and the person's held
object. UNKNOWN and ambiguous answers were permitted. No native action ran.

The [resolved-source manifest](evidence/family_observation_probe_v1/resolved_manifest.original.json)
and [launch freeze](evidence/family_observation_probe_v1/launch_freeze.json) bind
the selected inputs, source files and pre-query annotation hashes. There are
**five distinct visual triplets**, because case03 and case06 have identical
three-image hashes. Their own-ACK histories differ, so they are not identical
complete requests. Four questions per case are not independent task trials.

The [original independent assistant inspection](evidence/family_observation_probe_v1/independent_visual_annotations.original.json)
was blinded to the original model answers and private policy IDs. A root
assistant conservatively reviewed it **before these probe responses**, while
knowing prior task outcomes. This is partial blinding and **assistant-authored
visual reference, not human ground truth**. The
[frozen reviewed annotation](evidence/family_observation_probe_v1/annotation_manifest.frozen.original.json)
marks only **11 of 24 question/case entries scorable**: six pack-table bag sets
and five ready-table bag sets. All twelve loose-item and held-object entries
are unscorable; case01's complete ready-table bag set is also uncertain.
Private slot reservations, active-bag state or final hands cannot substitute
for what is visibly supported in an earlier image.

## Post-hoc reading of the raw claims

The following table is **manual qualitative inspection of the preserved raw
strings**, after seeing the responses. It is not repaired JSON, an official
parsed-answer table or an accuracy calculation. Every row remains a formal
`FORMAT_ERROR`; the answer records contain no accepted `parsed_answer`.

| Case | Raw claim: bags on pack_station | Pre-query assistant visual reference | Manual observation only |
| --- | --- | --- | --- |
| [case01](evidence/family_observation_probe_v1/case01/answer_record.json) | `backpack` | `toiletry_bag` | Different named bag |
| [case02](evidence/family_observation_probe_v1/case02/answer_record.json) | `backpack`, `suitcase` | `suitcase` | Adds `backpack` to the reference set |
| [case03](evidence/family_observation_probe_v1/case03/answer_record.json) | `backpack` | `toiletry_bag` | Different named bag |
| [case04](evidence/family_observation_probe_v1/case04/answer_record.json) | `suitcase`, `backpack` | `suitcase` | Adds `backpack` to the reference set |
| [case05](evidence/family_observation_probe_v1/case05/answer_record.json) | `suitcase` | `suitcase` | Same listed ID set |
| [case06](evidence/family_observation_probe_v1/case06/answer_record.json) | `backpack` | `toiletry_bag` | Different named bag; shares case03 images |

Each raw held-object claim says `visibly_empty`, although the narrow visual
reference does not certify the relevant hands as empty. This is not counted
as a wrong answer: those questions are unscorable. Likewise, loose-item claims
are not graded against hidden input slots. Case03 names `handheld_game` and
case06 names `crayons` despite their identical images; the differing ACK context
prevents attributing this difference to the images alone.

All six raw strings match their saved HTTP response content, retain their
fences, and have `finish_reason: stop`. Thus the recorded format failures were
not reported as token-limit truncations. No post-hoc claim count is promoted to
formal recognition accuracy, a confidence interval or benchmark performance.

## Execution evidence and interpretation

The [ready-server record](evidence/family_observation_probe_v1/server_health_ready.json)
pins `Qwen/Qwen3.8-27B` revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, BF16 on Pro6000 physical GPU0,
Torch 2.7.1+cu128 and Transformers 5.5.4 in the existing verified environment.
Parameters were frozen, trainable parameters and optimizer steps were zero.
Generation was greedy/non-thinking with a 512-token ceiling and at most
1,048,576 processor pixels per image. Every response records three image-token
groups, three processor grids and image hashes matching its selected inputs.

The [evidence manifest](evidence/family_observation_probe_v1/evidence_manifest_v1.json)
lists 23 preserved original files; all 23 matched their recorded SHA256s on
local readback. The summary SHA256 is
`e426ca9df857dd72a25b725d94be48da7007986ff0f210a4ff6ff97aa55bd958`.
The [owned cleanup](evidence/family_observation_probe_v1/owned_cleanup.json)
records server PID 3782155 with its exact start tick/argv and successful closure;
the [terminal controller state](evidence/family_observation_probe_v1/controller_state.json)
records completion, no error and released GPU lock. Original requests and
anonymous PNG packets remain in the external run/source archives.

This probe leaves both output formatting and current-state grounding as live
limitations. Crowded identity-label associations, partial table/hand occlusion,
and labels projected from native IDs remain observation confounds. The selected
final frames and limited visual references cannot attribute the earlier task
failures purely to proactive planning. Directly answering prompted state
questions also differs from spontaneous tracking during action selection.

Format-instruction clarification and camera/label review are separate possible
controls. A joint public-rules plus privileged-native-current-state control is
was subsequently launched separately; it is **not part of this probe result**
and its completed task outcome is pending. See the
[separate joint-control record](family_joint_information_control.md). No probe
rerun, repaired score, learning or generalization claim is included here.
