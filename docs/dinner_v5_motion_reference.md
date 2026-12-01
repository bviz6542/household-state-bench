# Dinner v5: raised knife hand and longer ladle cooking

The new scripted reference completed on Pro6000 physical GPU0 in
`outputs/dinner_v5_motion_run03`, seed `104680003`, source `eced8f1`.
This is a new visual/recipe version, not a rerun or improvement of the Qwen27B
v4 evaluation. No model was called and no weights were trained.

## What changed

- The knife-holding right-hand target is 8 cm higher. The left hand continues
  to stabilize the food. In the five native chopping poses, the right hand was
  14.76–14.91 cm above the left hand, with hand-target errors below 9 mm.
- Carrot and onion join the two tomatoes and potato. All five start inside the
  actual refrigerator, are transported, washed, chopped and added to one pot.
  The new foods are original project meshes, with separate closed body
  colliders and 2 mm margins. Their actual generated files and the ladle are in
  [the payload directory](../assets/payloads/dinner_preparation_v5/files).
- The person grasps an actual native ladle at the stove and follows four
  interpolated arm poses around a 3.2-second cycle. The ladle bowl remains
  inside the pot. This is an authored kinematic motion, not fluid/contact
  physics or a new mocap recording.
- Cooking now requires 25 seconds instead of 8. The clock accumulates only
  while fresh native evidence confirms the person at the stove, actual ladle
  grasp, bowl inside the pot and measured hand movement. The human is busy
  during stirring; the robot can continue table-setting work.

## Actual outcome and video

All five ingredients were washed, chopped and added. The same cooked pot and
seven table-setting objects finished on the dining table; the robot carried
the pot, both actors finished empty-handed, and the fridge and cupboard closed.
Native work took 119.0 seconds. The complete 10 fps video contains 1,221 frames,
including its initial frame and three-second final hold. A full decode returned
zero errors; no cut or speedup was applied.

The local video is
`build/dinner-reference/v5-motion/run03/dinner_v5_actual.mp4`, also copied to
Downloads as `hri-dinner-v5-stirring-20261201-v1.mp4`.
At approximately 23 seconds the raised-hand chopping pose is visible;
76.6–101.6 seconds show the ladle stirring. This is labeled **SCRIPTED REFERENCE**
throughout, and its progress overlay is not model input.

[Native results](evidence/dinner_v5_motion_run03/actual/result.json),
[current terminal evidence](evidence/dinner_v5_motion_run03/actual/terminal_native_evidence.json),
[events](evidence/dinner_v5_motion_run03/actual/events.json),
[stirring samples](evidence/dinner_v5_motion_run03/actual/stirring_audit.json) and
[decode result](evidence/dinner_v5_motion_run03/actual/video_decode.json)
are preserved. Frame metadata is stored losslessly as `frame_metadata.jsonl.gz`.
The independent JSON checker is `scripts/verify_dinner_v5_reference.py`.
Its [14 checks passed](evidence/dinner_v5_motion_run03/actual/independent_v5_json_audit.json).
The focused motion, recipe and workflow CPU suite also passed all 32 tests.

## Limits and preserved failures

This proves one primary-policy scripted reference. The other two authored
human policies have not been executed for v5. Stirring audits are sampled every
two seconds plus start/finish; they do not independently trace every 0.1-second
motion sample. Full trajectory/contact collision validation and model input
readability remain pending. The new 14-action model protocol/exporter/dispatcher
has not been connected or evaluated, so `model_runs=0` and broad
`native_ready=false` remain explicit.

Two earlier setup failures are retained separately: run01 exposed Python3.9
annotation incompatibility before video capture; run02 exposed oversized default
collision margins at the initial food clearance gate. They are not model task
failures. Fresh run03 passed all ten initial food-pair separation checks after
v5-only margin and spacing adjustments. Original v4 sources, timings and Qwen
results retain their meaning.
