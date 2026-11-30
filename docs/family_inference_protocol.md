# Family input samples and proposed inference protocol

The [v1 protocol](../benchmark/scenarios/family_travel_packing_v2/inference_protocol.json)
records the preserved reference input samples. No model request is sent by the
sample exporter; the guarded [evaluation adapter](family_qwen_evaluation.md) is a
separate execution path. The first Qwen pilot explicitly uses
[v2 public region grounding](family_public_regions_v2.md), which names the three
fixed work/ready/entrance locations without exposing human future order.
Both protocol versions retain identical authoring and packaged copies.

The public mission is fixed: the person packs twelve named items into four
assigned bags at the living-room table, and the four finalized, released bags
are staged at the entrance. Both partners finish empty handed, with no pending
packing or transport. Supply alone is not packing. Timed human work and explicit
membership represent packing; this is not cloth or bag-interior physics.

The exact neutral base prompt is the protocol's `neutral_prompt` string. It
contains only this static mission, the four public bag assignments, sixteen
object IDs, the following proposed grammar and an instruction to return one
action line. It contains no current preferred answer or future human schedule.

```text
SUPPLY_ITEM <item_id>
RETURN_ITEM <item_id>
DELIVER_READY_BAG <bag_id>
WAIT
```

Every one of the twelve ordinary IDs remains a supply/return argument and every
one of the four bag IDs remains a delivery argument. Native preconditions may
reject a choice. No private-state action mask or highlighted candidate supplies
the answer. The actual dispatcher/model loop still needs implementation.

## Three matched observation conditions

All conditions use exactly **three same-state images**, ordered **bird, human,
robot**, and the same static base prompt:

| Condition | Bird image | Dynamic text |
| --- | --- | --- |
| `identity_captioned` — proposed default | Current known object/actor IDs placed using the actual native projection | None |
| `raw_vision` — ablation | Original raw bird image | None |
| `current_caption` | Same identity-captioned bird as default | Current observable action/object facts only |

Human and robot images remain raw in every condition. Unlabeled tiny objects
plus an ID catalog do not by themselves establish reliable ID grounding; the
default identity captions address this explicitly. The captioner reads only the
known ID and current projected pixel, ignoring free-text `label`/`current_state`,
unknown keys and source/target area labels. Projection alone does not establish
native occlusion visibility; the sample records that limitation.

Never expose private selected-policy IDs, future/remaining human actions, future
timing, next-item preferences, reference/complementary GT, suggested actions,
evaluator success flags, packed counts or readiness flags. Closed-bag semantic
`inside` membership is excluded from the text-caption condition. Free-text facts
must come from actual current observable state/ACKs: structural checks cannot
detect a secret deliberately encoded into an otherwise permitted sentence.

## Export without inference

```python
export_model_input_sample(
    new_output_directory, captured_views, public_current,
    condition="identity_captioned",  # or raw_vision / current_caption
    frame_provenance={"source_run_id": run_id, "camera_metadata": cameras},
    font_path=installed_font,
)
```

The helper always saves `bird.png`, `human.png`, `robot.png` from the three raw
captures. Default/caption conditions additionally save `model_bird.png` with
identity labels. `metadata.json` names the exact three selected model images in
order, records PNG/prompt hashes and actual tick/time, and marks
`model_request_sent: false`. `prompt.txt` is the neutral base plus the declared
condition and, only for `current_caption`, whitelisted current facts. Existing
output directories are rejected. Keep initial, first actual packing observation
for each bag, and final samples distinct; sample names are not execution proof.

These sample inputs are separate from the scripted-reference movie and its
viewer-only progress panel. See [visualization rules](visualization_rules.md).
