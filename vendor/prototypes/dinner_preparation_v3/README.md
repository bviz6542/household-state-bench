# Dinner preparation v3: historical source/evidence archive

These seven implementation sources and ten run02 metadata files are byte-exact
copies from the existing 2026-11-29 dinner prototype. SOURCE_MANIFEST.json pins
every selected file. They are not installed as the new dinner_preparation_v4
controller. Their historical machine paths and native IDs are evidence, not
portable current configuration.

Actual run02 used tomato_a and tomato_b (two Tomato_1 instances), potato,
bread, two plates, two SPOONS, two procedural napkins and one procedural pot.
It overrode DinnerConfig defaults with wash=5 s, chop=4 s, cook=8 s. The class
default potato/tomato/egg tuple and 8/6/20 s do not describe that recorded run.
The same pot cooked on the stove and Spot carried it to table. The human's
plate_2/spoon_2/napkin_1/bread_side assignment is historical behavior only.

The old source bootstrap derives a new one-object initializer from episode536
in scene102817140. Its bootstrap evaluator is not dinner success. The old run
was a scripted kinematic reference, not a VLM/RL/model result. Historical
completion, poses, IDs and consumed seed cannot validate a new task version.
No original movie, imported mesh, scene asset or external motion PKL is copied
here. Imported source/asset terms are not broadened or relabeled CC0.
