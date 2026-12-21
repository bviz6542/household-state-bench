# Dinner v8: portioned soup and shared post-cooking work

The person prepares soup on the stove, then uses the ladle to fill two bowls.
The pot stays on the stove. **Either partner may deliver the filled bowls or
return the used knife and board to the sink-side supports.** Roles are not a
fixed object-to-actor assignment. Exclusive temporary claims prevent both
partners from taking the same object simultaneously.

## Goal and task flow

1. Prepare five ingredients: wash, chop and add each to the same pot.
2. Stir for four qualified seconds after each addition, then cook/stir for a
   separate 25 seconds.
3. Fill each of two initially empty counter bowls with two actual ladle
   dip/lift/pour/return cycles. Each bowl takes 12 qualified seconds. The same
   native bowl changes from empty to half-filled to filled only after observed
   geometric pour crossings. Soup is a staged visual abstraction, not fluid
   simulation.
4. Deliver both filled bowls and the seven table-setting objects to the dining
   table. Clear the used knife and board, keep the pot on the stove, close source
   containers and finish empty handed with no pending work.

The finite human controller still performs washing, chopping, cooking and
ladling. Transporting and clearing are shared capabilities. The authored
reference has private scheduling preferences; these are one possible execution,
not complementary-action GT or a permanent human/robot role restriction.
CPU tests run two opposite allocations of the same post-cooking objects to the
same semantic terminal state. One physical video alone cannot demonstrate all
possible allocations or human-policy generalization.

Ordinary payloads are five ingredients, seven table items and two soup bowls
(14). The knife and board bring the goal-object count to16; the stove pot and
ladle bring the interactable count to18. Native binding retains the historical
13-object map including the pot, with separate two-bowl and two-cleanup maps.
The dining goal has nine objects: two soup bowls and seven settings.

## Visual completion cue and captions

The observable cue is a **filled, released bowl on the serving counter**.
Merely reaching a hidden cooking timer is insufficient for delivery. The model
need not receive a dynamic "cooking finished" sentence. Native guards reject
empty/partially filled, held or claimed bowls without replacing the selected
action with an oracle choice.

The proposed selected images remain bird, human and robot from one tick. Bird
is a documented global-overview/fixed-kitchen composite with both original
sources and their separate camera metadata. The public movie shows a static
mission and clock, with no dynamic progress, action advice or READY caption.
Operator QA sources remain separate. The V8 model adapter/protocol is pending;
the new reference is not a Qwen result.
Before model evaluation, object-ID grounding must be checked without crowding
the pictures. The previous 64-choice/one-second-WAIT budget must also be reviewed
for this longer task; a reference movie alone does not establish that budget's
fairness. Neither historical score is transferred to V8.

The [actual historical Qwen-input review](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/dinner_qwen_caption_input_review.md)
found no large presentation panel in the inspected original model requests.
It did find crowded object/region ID labels in the selected bird inputs.
Consequently, large video-caption overlap is not an established cause of WAIT,
while small-label occlusion remains an observation confound. No additional
model query or causal comparison was performed for this review.

## Actual complete reference

Pro6000 physical GPU0 `outputs/dinner_v8_reference_run01`, seed `104720002`,
source `449e3bc`, completed in **272.6 native seconds**. The uncut 10fps movie has
**2,757 frames**, including the initial frame and a three-second final hold.
Every frame decoded without errors. All six independent saved-data checks pass.
The owned environment closed and native PID569534 exited. Model requests and
training steps are both zero.

| Actual work in this reference | Actor | Completion time |
| --- | --- | ---: |
| Fill soup bowl1, two scoops | Human | 247.0s |
| Fill soup bowl2, two scoops | Human | 259.1s |
| Return used board to sink side | Spot | 245.9s |
| Return used knife to sink side | Spot | 250.1s |
| Deliver soup bowl1 to dining | Spot | 263.1s |
| Deliver soup bowl2 to dining | Human | 272.5s |

Both bowl intervals contain twelve actual qualified native/workflow seconds.
The same pot remains on the stove; all nine dining objects and both cleared
tools are currently supported and unheld. The allocation above describes this
single authored policy03 execution, rather than a capability restriction.

The movie is at `build/dinner-reference/v8-serving/run01/dinner_v8_actual.mp4`
and Downloads `hri-dinner-v8-shared-serving-20261202-v1.mp4`. Around3:55–4:20
shows portioning; the remaining interval shows shared delivery and cleanup.
The raw kitchen samples distinguish an empty white bowl from a yellow filled
bowl without a readiness caption. Five selected-state bundles preserve three
images plus both original bird sources and camera transforms.

[Actual result](evidence/dinner_v8_reference_run01/actual/result.json),
[events](evidence/dinner_v8_reference_run01/actual/events.json),
[native portion evidence](evidence/dinner_v8_reference_run01/actual/portion_motion_audit.json),
[independent checks](evidence/dinner_v8_reference_run01/actual/independent_v8_json_audit.json)
and [whole-video decode](evidence/dinner_v8_reference_run01/actual/video_decode_v1.json)
are preserved. Large generated movies/PNGs remain external/local; large JSON
and JSONL records are losslessly gzip-compressed in the evidence archive.

## Calibration, failures and remaining limits

Five setup attempts preceded this one full reference; these are six engineering
executions, not six human strategies or model trials. Their source snapshots,
consumed seeds and failures remain unchanged:

- Probe01: initial human home was too far for the wrist IK.
- Probe02: a guessed serving stance was outside the usable navmesh.
- Probe03: ten sparse joint poses deviated from the intended Cartesian path.
- Probe04: the denser path exposed an initial resting observation that the setup
  checker incorrectly required to be moving.
- Probe05: actual navmesh routes, all wrist targets and continuous twelve-second
  motion intervals passed for both bowls. The full run freezes this calibration
  and physically walks to the selected stances. Thirty-seven wrist poses follow
  the same declared path and timing. No reach or motion threshold was loosened.

The corrected setup check credits only the final120 valid control samples over
exactly twelve native seconds. A narrowly identified initial immersed, stationary
dip may precede those samples and earns zero work time. Raw failed receipts are
preserved. The actual full reference needed no such rest exclusion.

There is a **known visible spatial-overlap problem**: around245/253 seconds in
the kitchen and272 seconds by the dining table, Spot and the human's lower body
appear to overlap. Whole-body path separation/contact is not passed. Do not use
the successful goal audit as evidence of collision-free transport. This needs a
separate low-level navigation fix before a polished benchmark release.

`native_ready=false` remains. Only policy03 has this complete V8 reference;
other policies, object grounding, rights review, contact/clearance and the new
17-action model protocol remain pending. Shared transport also makes human-only
completion possible in principle: future evaluation must include human workload
and timing baselines, rather than assume task success alone proves cooperation.
