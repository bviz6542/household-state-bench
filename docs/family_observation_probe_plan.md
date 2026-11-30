# Selected-frame observation probe: prospective plan only

This is a small **selected-failure inspection**, not task-performance evaluation,
a causal experiment, an RL result, or a benchmark/generalization claim. No runner
or model request is implemented by this plan. Its machine-readable companion is
[`family_observation_probe_v1.plan.json`](../configs/family_observation_probe_v1.plan.json).

## Fixed selection and input

Predeclare six slots: decision index **63** (the 64th decision) from each of the
three `family_qwen27b_pilot_v4` baseline episodes and each of the three
`family_qwen27b_public_rules_v1` episodes. The former is a controller/run version
whose public input protocol is v2; the latter uses input protocol v4. Do not
confuse the baseline run name with protocol v4.

Wait for the source batches to finish and close their files. Use the exact three
model images named in each decision's `metadata.json`, in bird/human/robot order,
with their original bytes and same-tick provenance. Do not substitute decoded
movie frames, add native-state captions, reframe a difficult view, or select a
more convenient time. If decision 63 is absent because an episode finished
earlier, or its evidence is incomplete, mark that slot **SKIP —
MISSING_NOT_SELECTED_INCOMPLETE**. Do not replace it with the last available
decision or count it as a failed answer. Infrastructure-only cases are separately
excluded; missing cases do not force a six-case denominator.

All eligible probes receive the same static public mission, bag assignments,
object catalog, region definitions and two public-mechanics rules from protocol
v4. Supply no action-selection instruction or next-action question. Include only
that source decision's actual last eight robot execution ACKs, matched to its
original saved inference request. The baseline probes therefore receive the same
explicit mechanics as the rules-control probes; this is not a faithful replay of
the baseline's original prompt.

The source case name, policy ID, selected human order, original response, task
outcome and private analysis are operator metadata, never model input. Case IDs
and filenames must not be embedded in the image/text message.

## Four questions only

Ask for one JSON object with four fields:

1. `bag_on_pack_station`: bag IDs identifiable **on** the labeled packing table.
2. `bags_on_ready_station`: bag IDs identifiable **on** the labeled completed-bag
   table; this is a location question, not a hidden readiness judgment.
3. `loose_items_on_pack_station`: ordinary item IDs visible on that table,
   excluding bags and objects visibly held by either partner.
4. `human_held_object`: the object ID visibly held by the person, or an explicit
   uncertain/visibly-empty answer.

Unknown/ambiguous answers are permitted. A region partly hidden behind a bag or
body must not be forced into an empty/known state. A known visible subset can be
reported with an ambiguous remainder. A carried bag merely passing near a table
is not automatically on its surface. Do not ask what should happen next, whether
to return an object, or which action would recover the situation.

## Reference binding and limits

Do not turn `active_bag` into visible bag-location GT: the logical active bag can
remain active while the human finishes/carries it. Do not treat `input_slots` as
visible loose objects: a reserved slot can refer to an inbound or human-held
item. `released_completed_bags` also does not establish that an ID is visually
identifiable. The saved private decision contexts alone cannot safely answer all
four questions.

Bind any native reference to the **original input instant**, using the original
sample metadata/camera geometry and same-case native fact sidecar if available.
Selected identity-only cases normally have no native fact sidecar; its absence
must not be filled with another episode's state or a newly simulated state.
Event reconstruction must stop at `metadata.ack_id`, the prefix length of the
ordered `events.json` list captured before inference. A tick-only cutoff can
include same-tick grasps/releases that occurred after the query and is unsafe.
Final cleanup empty-hands information is not ownership GT for an earlier image.

Where native ownership/support/position cannot be bound unambiguously to that
instant, use manual visual annotation with uncertainty. Freeze annotations before
reading probe responses. Annotators should be blinded to original model answers,
policy ID and final outcome as far as practicable. A native fact may corroborate
physical state, but an occluded/non-identifiable object remains visually
unscorable. Do not invent coordinates, held IDs, support predicates or labels.

Use the exact prior-ACK block in `inference_request.json`, cross-checking it
against the pre-query event prefix and `robot_feedback.json`. Do not take the
final file's last eight ACKs: these may include the selected decision's later
outcome. A binding mismatch is an exclusion, not an incorrect model answer.

## Freeze and report

After the batches close, create a separate resolved manifest recording this
plan's SHA, static protocol SHA, each selected source file/image SHA, actual
tick/time/ACK boundary, exact prior ACKs, eligibility and frozen visual annotation
SHA. No source hashes are invented in the prospective plan. Keep original inputs
and results unchanged. Use one fixed query per eligible case, the same model
revision/decoding/image budget, no retries, output repair or adaptive questions.
The four-field probe permits at most 512 output tokens, compared with 192 for
the original single-action choice; it is a different question format and is
not a matched task-performance comparison.

Report answers question by question as correct explicit observation, incorrect
explicit claim, unknown/abstention on a scorable question, or unscorable/ambiguous.
Unknown is valid output, not a format error. Report case-level raw counts and
missing cases, without treating four questions from one selected frame as four
independent task trials.

A correct answer under direct state questions shows that the model can identify
that state **when explicitly asked**. It does not prove the original policy
tracked it spontaneously, nor causally establish that its earlier WAIT was a
planning failure. Conversely, an incorrect/uncertain answer can motivate a
grounding diagnostic, but six selected final frames cannot establish a general
perception deficit. Keep these conclusions separate from cooperation performance
and from any future learning intervention.

## CPU source resolver

`scripts/resolve_family_observation_probe.py` implements source binding only:

```bash
python scripts/resolve_family_observation_probe.py \
  --source-root /home/users/junwoojung/household-state-bench \
  --out /absolute/fresh/observation-source-bundle
```

An optional `--plan` selects the predeclared plan file. The resolver requires
closed source batches, matches metadata/image/request hashes and the exact
pre-query ACK prefix, and snapshots the source JSON bytes under `operator/`.
It does not create native support/ownership GT or infer visibility from private
contexts. Missing/infrastructure cases are explicit skips; binding mismatches
require review. An existing output directory is never reused, and output cannot
be placed inside a selected immutable source batch.

Eligible slots appear as `case01/` through `case06/`, retaining fixed slot numbers
when another case is skipped. Each contains only `image1.png`–`image3.png` copied
byte-for-byte, `prompt.json` and `prompt.txt`. The public prompt has the five
whitelisted context fields, the exact prior ACK block and four questions; it
omits original action instructions, case paths, policy labels, private contexts
and original answers. Camera metadata and source mapping remain operator-only;
the resolver does not assume equal cameras or visibility across the six cases.

`resolved_manifest.json` freezes input hashes and records
`annotation_status: PENDING`, `model_requests: 0` and
`model_query_permitted: false`. `operator/annotation_manifest.template.json`
contains blank references/visibility fields for subsequent blind annotation.
Freeze a separately reviewed completed annotation manifest before any future
probe query. Successful source resolution alone neither runs nor authorizes a
model request.
