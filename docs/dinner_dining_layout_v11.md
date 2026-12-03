# Dinner V11 prospective dining layout

The preserved Qwen V2 run (seed115700002) stopped while its human partner held
the second filled soup bowl. Its recorded seven-setting state left no pair of
positions for the existing two conservative bowl envelopes. The original7x7
sampler,40mm planning clearance and25mm reservation padding are retained.

The opt-in `inset_columns_v11` profile changes the dining destination X offsets
of the two plate/spoon/napkin columns from +/-0.23m to +/-0.21m. The existing
transport carries each setting to its prospective target. Object sizes, source
locations, work requirements, actor capabilities, human policies, observations,
action grammar and timings retain their current definitions. Existing runs use
`original_v9` by default. This profile adds no new post-release repair. The
inherited robot/legacy path still uses a kinematic endpoint assignment after
desnap, or `place(apply=True)`; the natural human path performs arm motion and
release before support verification. Existing identity, grasp, support and
release-margin checks remain, but this is not evidence of identical human/robot
physical carry/lower actuation or force contact.

The recorded geometry, translated by the declared20mm offsets with all shapes
and guards fixed, admits110 ordered two-bowl pairs including the original
reservation padding. The old geometry admits zero. This is a CPU geometric
regression using one saved bowl envelope for both candidates, with the seven
saved setting boxes translated at fixed rotations. It is not a new joint two-slot
reservation algorithm or a guarantee for every first placement. New human/robot
release rotations, navigation, support and final current-state completion require
a fresh native reference before Qwen evaluation.

Run the revised reference with `--dining-layout-profile inset_columns_v11`.
Freeze that profile and a fresh seed in the normal owned GPU0 run. Preserve the
earlier interruption. A complete native reference and its closed original movie
remain pending until actual execution; no new model result is claimed here.

## Separate full-horizon VLM condition

`dinner_v11_full_horizon_qwen27b_v1` declares1024 choices and900 native seconds.
It preserves the original public action vocabulary, three current images,
last-eight own ACKs, greedy192-token non-thinking original27B inference, human
policy and primitive timings. Its public mission states the larger choice
guard. Existing64-choice input/worker conditions retain their original behavior.
The larger guard allows waiting through human preparation without forcing the
robot to stop making decisions after the early part of the task. Actual call
count and any remaining guard censoring are still recorded.

Layout and call-budget conditions both differ from the historical failed run;
a future outcome difference is not a causal estimate of either change alone.
The new worker requires an actually successful, closed V11 native reference,
unchanged physical/task/calibration source hashes and scripted-reference-path
AST parity where the model-only entry branches differ. Model-only code is
explicitly identified; no historical reference is renamed as V11 evidence.
