# Dinner Qwen input/client v1: CPU preparation

V1 below is the preserved authoring contract. The separate [v2 composite/native
pipeline](dinner_qwen_v2_pilot.md) has now completed its [first actual pilot](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/dinner_qwen_pilot_v1_results.md).
V1's authoring counters and input definition are not rewritten to describe v2.

This is **not ready for model evaluation**. The new public protocol and client
are CPU preparation only, with zero Dinner model requests, model runs and
training runs in their authoring snapshot. Actual native execution, fixed-camera
coverage and readable cooking-state cues must pass a separately recorded gate
before an operator launches inference. Existing scripted reference results do
not establish this new input path's readiness. Source `NOT_RUN` fields are
preserved authoring records; later execution requires its own receipt.

The [protocol](../benchmark/scenarios/dinner_preparation_v4/inference_protocol_v1.json)
and packaged copy bind the actual v4 task: eleven objects, three ingredients
(`tomato_a`, `tomato_b`, `potato`), the same `meal_pot`, and seven settings.
The final dining surface requires that same cooked pot plus the seven settings,
eight released objects in total. The human washes, chops and adds ingredients
and supervises timed stove cooking; the human can also help with unclaimed
settings. Spot supplies fresh ingredients, places settings and serves the pot.
The public recipe specifies necessary per-ingredient dependencies without
dictating the robot's sequence or the selected human priorities.

The fixed twelve strings are:

```text
SUPPLY_INGREDIENT tomato_a
SUPPLY_INGREDIENT tomato_b
SUPPLY_INGREDIENT potato
PLACE_SETTING plate_1
PLACE_SETTING plate_2
PLACE_SETTING spoon_1
PLACE_SETTING spoon_2
PLACE_SETTING napkin_1
PLACE_SETTING napkin_2
PLACE_SETTING bread_side
SERVE_POT
WAIT
```

These names supersede the observation draft's proposed `SET_TABLE` and
`SERVE_POT meal_pot` for this new interface only; historical draft/evidence
remains unchanged. A future dispatcher must enforce actual fridge sourcing,
open/pick/close/transport/release evidence, ownership and cooking guards. Merely
calling `DinnerWorkflow.start_transport` is insufficient to enforce fresh
fridge sourcing. No dispatcher/native adapter is claimed by this CPU client.
All twelve strings stay in the menu at every decision, including currently
invalid commands. There is no `robot_tasks()` mask, recommended next action or
automatically selected fallback. The parser trims outer whitespace only and
preserves invalid answers without repair.

## Exporter/client contract

Import `load_inference_protocol`, `build_request` and `LocalDinnerQwen` from
`household_state_bench.dinner_qwen_policy`. Endpoint verification and model
provenance reuse `LocalFamilyQwen`; Dinner has its own catalog, request binding,
ACK formatter and parser. Family/client/server sources remain unchanged. Merely importing
the module or building a request starts no model or native environment.

Each sample contains archived raw bird/human/robot PNGs, `model_bird.png`, exact
UTF-8 `prompt.txt`, `own_ack_prefix.json` and `metadata.json`. The model receives **exactly three**
same-tick images in bird/human/robot order, with ID/position assistance only on
bird and raw human/robot images. Bird labels are explicitly
`NATIVE_CURRENT_PROJECTION_NOT_PURE_RGB`: current native projections can help
identify even occluded centers and are not visibility-verified RGB recognition.
Fixed region labels are fridge, input_counter, sink, chopping_board, stove,
cupboard and dining_table. Object/actor IDs and static region names must not
encode current readiness, future policies or progress. Human/robot cameras are
external tracking views, not necessarily eye cameras.

Metadata schema `dinner_model_input_sample_v1` requires `scenario_id`,
`protocol_version: v1`, `protocol_sha256_kind: packaged_file_bytes`, protocol
SHA256, `condition: identity_captioned`, the assistance label above, and false
`privileged_current_state`, `viewer_progress_in_model_inputs` and
`future_human_plan_included`. It records nonnegative integer `tick`, `frame_id`
and `ack_id`, finite nonnegative `native_time_seconds`, and
`same_simulation_tick: true`. `model_image_order` is bird/human/robot;
`model_images` has three rows `{view,path,sha256,tick}` with a shared tick and
paths `model_bird.png`, `human.png`, `robot.png`. `prompt` is
`{path: prompt.txt,sha256: ...}`. `prompt.txt` must equal `neutral_prompt` bytes,
without an added newline or dynamic suffix. Cameras/source/phase names remain
operator-only. Metadata is an adapter attestation, not proof of pixel fidelity
or visibility.

Before taking the images, the caller freezes the **full** completed robot ACK
prefix and passes it as required `own_ack_prefix` to
`export_dinner_model_input`. The exporter validates every row and writes its
canonical JSON bytes. Metadata `own_ack_boundary` records schema
`dinner_own_ack_boundary_v1`, path, SHA256, full `prefix_count`, `selected_count`,
the separate `event_prefix_ack_id`, `capture_tick`, `capture_frame_id`,
`prefix_frozen_before_capture: true` and
`selection: LAST_EIGHT_FROM_FROZEN_PREFIX`. The event-prefix ID can include human
events; it is not the robot ACK count. This remains a caller capture attestation.

The client verifies that saved file's full hash/count and capture boundary,
requires its supplied feedback to equal the full frozen prefix, and appends
only the final eight rows **from that saved prefix**, plus the same twelve-string
list. It rejects even a later same-tick ACK; a timestamp check alone cannot
establish which ACKs preceded the images. It never uses `finalfeedback[-8]` to
recover a sample's feedback. Feedback has exactly `action,outcome,success,tick_start,
tick_end,detail`; no ACK may extend past the image tick. Free-text ACK
producers remain responsible for keeping details truthful and free of private
policy/progress information. No private timer, washed/chopped/added set,
`meal_ready`, selected human policy, future action or viewer overlay enters the
model prompt. Current native-state text is not an input condition in v1.

Dinner additionally permits `EXECUTION_FAILED` with `success:false` for an
accepted macro that subsequently fails. It remains distinct from a rejected
precondition in the saved prefix and model text. All ACK outcome/success pairs
must agree; this formatting support does not choose whether the native runner
continues after an execution failure. The shared Family outcome enum is unchanged.

Decoding stays greedy/non-thinking with 192 output tokens on the pinned
Qwen27B revision. The client saves exact requests/responses, source/image/prompt
hashes, raw output, latency and strict parse/error records. It requires the
unchanged action server's auditable three image-token groups. It neither starts
a server nor changes GPU allocation. Future execution uses physical GPU0 only.

`WAIT` is one native second. The public evaluation stops are 64 choices and
500 native seconds; they introduce no household capacity constraint or new
task deadline. Native time pauses during HTTP inference, whose wall time must
be recorded separately. The static cooking legend explains the authored pot
surface convention and that steam can persist after cooking. Its readability
is **UNVALIDATED** here; it is neither a hidden ready flag nor physical cooking.
CPU checks verify protocol/source identity, wire privacy, strict actions,
same-tick/hash binding and mock endpoint behavior. They provide no model score,
native/camera pass, learned manipulation or RL result.
