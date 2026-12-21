# Native collaboration video and model-input rules

## Current dinner V8 goal and V9 motion checks

The V8 task leaves the same pot on the stove. The human portions soup into two
separate bowls; either actor may carry a filled bowl or tidy the knife/board.
The filled bowl is the intended visual handoff cue. Do not describe the earlier
V7 pot transport below as the current V8 completion signal.

The opt-in `natural_v9` preparation profile changes native motion execution,
not the public goal or model reasoning. Render actual reach, grasp, lift, carry,
lower, release and retract, including the return to upright after a low pickup.
Review working frames and transitions for elbow direction, wrist/handle alignment,
finger grip, left/right hand separation and counter clearance. A small endpoint
error or a valid grasp attachment does not establish that a hand looks natural.
Record the separately selected portion profile; mixed natural preparation and
legacy serving must not be presented as a fully qualified natural serving motion.

Keep the full uncut reference alongside any clearly labelled closeup preview.
Viewer panel borders, mission text and clock are not the model's input canvas.
Model exports have their own versioned image and caption contract; inspect those
actual saved PNGs before attributing a model failure to overlapping viewer text.

## Dinner v7 fixed kitchen observation

Dinner v7 explicitly extends the bird image into a fixed 1200x800 composite:
global overview in `[0,0,600,800]` and a 600x600 kitchen source in
`[600,100,1200,700]`. Human and robot remain separate same-tick images. Three
selected images therefore use four native camera sources. Keep both raw source
PNGs, each actual camera matrix and the affine panel transforms. Never assign
one projection to the composite. The kitchen camera is selected from public
station geometry once, then frozen; readiness must not change its pose or crop.

The human's actual stove-to-serving-counter pot transport is a persistent visual
handoff cue. Public inputs contain a static mission and static action catalog,
with no READY/progress/current-action/future text. The public reference viewer
also avoids these dynamic hints and shows a static mission and clock only.
Operator-only hand/stove QA sources stay separate. The reference remains labeled
SCRIPTED REFERENCE and does not establish a model's ability to read the cue.
See [V7 execution and limits](dinner_v7_reference.md).

## Family reference layout

Use `household_state_bench.family_visualization` for a single current native
world: a large overhead view, two lower Spot/human tracking views, and a right
current-facts panel. Keep short identity labels attached to their actual current
world positions through the overhead camera's recorded projection matrix.
Actor cameras follow current actor transforms. They are external cameras, not
robot-eye observations. Preserve obstructions and record fallback-camera metadata.
Human work cameras test fixed forward distances 1.2, 1.6, 2.0, 2.4 and 3.2
metres, then a bounded 0.9-metre close fallback, with the same current native
ray check. The target is at least 0.25 metres above the actual work target so
the working face is not deliberately framed below the hands. The 0.9-metre
view cropped the face in an inspected native sample; it is no longer preferred.
Only camera selection changes; the human and furniture do not move. Actual
encoded face/hand/desk framing still needs visual inspection.

The user-supplied archive contains five historical videos. Actual family 9501
and office 9505 samples were inspected at their introductions and at 40 seconds;
the latter display separate reference/Qwen worlds, each with overhead and two
tracking views. Their spatial labels and camera hierarchy inform this layout.
They do not supply a new four-bag result. A single scripted run must never be
drawn as an invented reference-versus-Qwen comparison. The inspection receipt is
[`reference_inspection.json`](../benchmark/visualization/reference_inspection.json).
Original source videos and extracted frames remain external/local inspection
artifacts, not republished repository payloads.

## Two separate rendering paths

```python
captured = capture_native_views(
    sim, robot=current_robot, human=current_human,
    overhead={"eye": bird_eye, "target": bird_target},
    labels=current_identity_positions, human_work_target=current_work_target,
    visualizers=visualizer_cache,
)
public = {
    "tick": control_tick,
    "native_time_seconds": measured_native_world_time,
    "robot_action": current_robot_action,
    "human_action": current_human_action,
    "captions": current_factual_captions,
}
model_inputs = make_model_inputs(captured, public)
viewer_frame = compose_frame(captured, public, demo_progress=current_demo_status,
                             font_path=installed_korean_font)
```

- `capture_native_views` lazily imports the native visualizer. It does not create
  an environment, step physics, set poses or start a model. Reuse its returned
  `visualizers`; preserve its per-frame `cameras` and `projected_labels` records.
  An optional read-only ray callback tests candidate camera visibility. Without
  one, visibility remains explicitly untested.
- `make_model_inputs` returns the original three Pillow frames and whitelisted
  public current facts. It does not return the viewer composition or progress.
  Policy inputs may include object IDs, current position/support/ownership and
  actual action feedback, under the scenario observation contract.
- For reviewable proposed model inputs, `export_model_input_sample` archives all
  three raw views and explicitly records which three model images are selected.
  The proposed default adds identity-only labels to the bird image; a raw-image
  ablation and a separate current-caption condition are declared in the
  [inference protocol](family_inference_protocol.md). No exporter sends a request.
- `compose_frame(views, public_current, demo_progress=None)` returns a Pillow
  RGB image at 1600×1200 by default. `views` can also be a bare dictionary of
  three Pillow images named `bird`, `robot`, `human`.
- `demo_progress` may display the four bags' **current** packed counts, readiness,
  released entrance placement and empty hands. Its panel is marked **VIEWER ONLY /
  NOT MODEL INPUT**. The entire composed movie is a viewer artifact; do not feed
  it to the policy. A title always identifies **SCRIPTED REFERENCE**.

Never encode selected private human variant IDs, future/remaining human order,
future timing, evaluator goal flags, complementary GT, next-action hints, or
candidate highlighting into model captions, labels, images or action menus.
The structural whitelist cannot establish the truth or appropriateness of a
free-text caption: derive these strings from actual current observations and
ACKs. Model prompts must not receive the archived reference's target-state
screens or the display-only progress panel.

## Explicit multi-camera model composites

The default helpers above keep three native views. A versioned condition may
instead use three model images from more than three native cameras, as in the
[Dinner v2 composite](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/dinner_qwen_v2_pilot.md). Record both counts explicitly.
Keep every raw source, actual camera matrix, equal native capture time and SHA;
store the composite separately with panel rectangles and resize/crop transforms.
Never call a composite raw bird or assign one world projection to all panels.
Literal place labels and declared identity grounding are permitted; readiness,
progress, future human plans and recommended actions remain excluded.

Freeze public setup camera/crop rules independently of readiness. Validate the
final model-processed pixels as well as the raw camera geometry. Assistant
readability is not proof of VLM recognition: [Dinner's four-question probe](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/dinner_surface_probe_v1_results.md)
did not distinguish the selected coloured-piece inputs. A new crop condition
needs a new schema and separate evidence, not an overwrite of prior inputs.

## Complete recording and provenance

Record the initial state (tick 0) or first control tick and every subsequent
control tick through the actual stop. Keep actions, waits, recoveries and failures.
Do not trim the first work, skip idle intervals, speed up selected actions, or
replace a difficult view with a synthetic floor plan. Capture all three views
at the same paused native state before advancing again. Use measured native
timestamps; encoding FPS and wall-clock inference time are separate quantities.

Store frame index, control tick, actual native timestamp, camera matrices,
source/raw-image hashes and the corresponding actual action/ACK/event record
links. A visible caption alone does not establish that an action succeeded.
Retain original native run metadata, consumed seed, sources, all actual events,
raw policy outputs when applicable, termination reason and owned-process exit.
Record any final hold explicitly with `final_hold: true`, the repeated last
native tick/time and a visible **FINAL HOLD** label; it is not additional work.
`audit_frame_sequence` rejects skipped/reordered ticks and untagged repeated
native time, but it validates supplied metadata only. Also decode the final
video and verify encoded frame count and full source-to-video alignment.

Human packing must be described according to its actual implementation. A timed
static pose and explicit bag membership do not establish cloth, zipper, bag
interior, hand-contact or force simulation. Label a scripted reference as such;
its completion is not VLM/RL performance or an equally informed baseline.

Pillow is a lazy rendering dependency, already needed by the native video path;
CPU definition commands remain dependency-free. On Linux pass an installed
Korean-capable font explicitly. Font availability and camera visibility must be
checked in actual output, not inferred from this helper's import success.
