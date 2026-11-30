# Public region grounding for the first Qwen pilot

Version 1 labeled sixteen movable object IDs but did not visually ground the
task-defined work/ready tables. In the actual reference input, several wooden
tables are visible. The ready table's role is an authored task convention, not
something determined uniquely by its appearance. Before the first inference,
version 2 therefore adds three fixed public location names to bird view:

| ID | Public meaning | Native anchor |
| --- | --- | --- |
| `pack_station` | The human packs at this work table | Work-table centre and measured top |
| `ready_station` | The human places finished, released bags here | Completed-table centre and measured top |
| `entrance` | Robot delivers those bags here | Mean of declared entrance positions and measured floor |

The person packs at `pack_station`, then puts a finished, released bag at
`ready_station`; the robot carries it to `entrance`. These are static skill/task
semantics. Which bag the human chooses next remains hidden. Region names appear
at the same fixed public positions in every state and human policy, including
when no bag occupies them. They are not conditional readiness flags.

The [new protocol](../benchmark/scenarios/family_travel_packing_v2/inference_protocol_v2.json)
and its packaged copy keep the original sixteen object IDs, twenty-nine action
strings and exact three-image order. Region IDs are **not objects or action
arguments**. Dynamic packed counts, membership, private policy IDs, future order
and recommended actions remain excluded. Labels render only whitelisted IDs;
free-text source labels/current-state fields are ignored.

`add_public_region_anchors` derives positions only from native public furniture
and entrance geometry, projects them with the actual bird camera, and never
reads the human controller or evaluator. V2 captioned export requires each of
the three projected regions exactly once. Raw bird/human/robot PNGs are always
archived unchanged. The raw-vision ablation is allowed to omit all captions.

Call `load_inference_protocol(version="v2")` and
`export_model_input_sample(..., protocol_version="v2")` for this condition.
The no-argument defaults remain v1. Qwen's evaluation adapter explicitly selects
v2, writes its protocol version/file hash, and snapshots both new JSON copies.

Original v1 JSON, frozen native reference files, video and saved samples remain
unchanged. No native task, physical layout or human policy was changed, and no
reference rollout is rerun for this overlay-only control. No Qwen outcome is
asserted by making this input change; it removes one avoidable grounding
ambiguity before interpreting later coordination failures.

The preview below applies v2 captions to saved native reference images. It is an
offline input example with unchanged raw image pixels, not a new simulator or
model result. Its [receipt](../benchmark/visualization/family_public_regions_v2_example.json)
binds the protocol and rendered-image hashes.

![V2 public work, ready and entrance labels](../benchmark/visualization/family_public_regions_v2_example.png)
