# Dinner run05: raw cooking-completion cue inspection

**The native task succeeded, but these actual raw inputs do not demonstrate a
readable cooking-completion cue.** All six original PNGs were inspected:
bird/human/robot immediately before and first after the recorded ready boundary.
The pot contents are too small/hood-obscured in bird and not readable in either
actor view. Keep meal-cue readability **UNVALIDATED** and `native_ready=false`.
This is an observation-gate failure to demonstrate readability, not a failed
native task or evidence that the helper's stage transition did not execute.

The [actual result](evidence/dinner_raw_cue_run05/result.json) and
[independent audit](evidence/dinner_raw_cue_run05/independent_audit.json) record
seed **104620008**, 79.8 simulation seconds, 829 encoded frames and ten passing
native/video checks. The same pot ID383 was served. Dinner model requests and
training steps remain **zero**. This inspection made no native/model request,
source change, camera change, synthetic frame or raw-image crop.

## Exact input pair

The [sampling receipt](evidence/dinner_raw_cue_run05/meal_ready_triplet_qa.json)
is explicitly operator-only and says `CAPTURED_NOT_READABILITY_VALIDATED`.
It binds the last recorded non-ready frame to the first recorded ready frame;
these are not sub-tick images at the precise event instant.

| Pair member | Simulation tick / frame ID | Actual native time | Original views |
| --- | --- | ---: | --- |
| before | 600 / 600 | approximately 60.000 s | bird, human, robot |
| after | 601 / 601 | approximately 60.096 s | bird, human, robot |

[Before metadata](evidence/dinner_raw_cue_run05/raw_view_samples/before_meal_ready/metadata.json)
and [after metadata](evidence/dinner_raw_cue_run05/raw_view_samples/after_meal_ready/metadata.json)
retain actual matrices, dimensions and PNG SHA256. The six original images are
external local outputs under
`build/dinner-reference/raw-cue-run05/original/raw_view_samples/{before_meal_ready,after_meal_ready}/`.
They were viewed as original full images, not substituted decoded movie frames,
enlarged diagnostic windows or newly composed illustrations. PNG media is not
copied into Git. Phase names and readiness-triggered sampling metadata are for
operator QA; they must not become model text or an answer label on the images.

## Findings from all six originals

| View | Before | After | Cooking-versus-ready contents distinguishable? |
| --- | --- | --- | --- |
| bird, 1200×900 | Whole-house overhead; a tiny orange fragment appears at the stove under/near the hood. | Same tiny, partly obscured stove area; no reliably readable chunk/smooth-surface distinction. | No readable difference established. |
| human, 776×400 | Tracks the person away from the stove toward the dining area. Pot contents are absent. | Same activity/area with ordinary tracking movement; pot contents remain absent. | No. |
| robot, 776×400 | Tracks Spot by the island; a stove edge is at the left image boundary, without readable pot contents. | Same framing and no readable pot contents. | No. |

The inspected raw images contain no `READY` label or viewer progress panel.
The before/after PNGs differ, but differing whole-frame hashes do not prove a
visible meal-stage change: the person and other scene details can move.
No claim is made that a pixel region was proved to be a complete visible pot
mask or that a hidden soup surface can be recognized through the hood.

The final native visual audit records `same_props_submerged_chunks_v1` at
`served`, with the original pot and decorative IDs retained and the three
decorative centers at local y0.073 versus soup center y0.095. That supports the
recorded helper state and same-instance implementation. It does not make the
completion cue readable in the six inspected images.

## Camera invariance and projection limits

Bird **eye, target, view matrix and projection matrix are identical** across the
pair: eye `[-8.8, 13.3, -4.6]`, target `[-8.8, 0.3, -4.59]`.
The robot camera is also unchanged. The human eye/target/view change normally
with the moving person; its projection matrix is unchanged. Sampling the
boundary did not move the bird camera to reveal the answer.

The actual pot center remains approximately
`[-11.40459, 1.01259, -0.35466]`. Its bird center projection is unchanged at
approximately **(727.15, 243.21)**, with `on_screen=true` and
**`occlusion_tested=false`**. A center lying within the frame does not establish
that the pot rim, soup surface or decorative chunks are visible or legible.
The actor-camera `clear=true` test concerns their current actor target and does
not certify the stove contents elsewhere in the scene.

The [public-station camera plan](evidence/dinner_raw_cue_run05/dinner_bird_camera_plan.json)
remains **`UNVALIDATED_CANDIDATE_PLAN_NOT_APPLIED`**. It proposes a tighter view
from fixed public station anchors, but full dining-surface bounds were not
supplied and no native hood/content visibility was established. Station-center
projection is not full-surface coverage, native occlusion clearance or content
readability. Neither that plan nor an on-screen center passes this gate.

## One next change

Review **one fixed task-specific bird camera** on the open kitchen/room side,
with an oblique elevated view that can see the pot contents under the hood.
Choose it once at setup from the public fixed kitchen stations, full dining
surface geometry and actual scene rays. It must retain fridge, input counter,
sink, board, stove/cupboard and the dining surface in the declared public view.
Verify actual projection, hood/content rays and raw image readability before
accepting it; if no such candidate passes, retain an explicit failed/unvalidated
camera check rather than crop away goal surfaces or force a clearance result.

For that next check, leave pot placement, actors, task flow, contents cue,
timings and other cameras unchanged. Do not add another placement change,
fourth image, readiness-driven camera switch or readiness caption. This is a
single camera proposal for review, not an implemented fix or predicted pass.
Repeat the same operator-only raw boundary capture to test whether the cue can
actually be read while the person is away from the stove.

## Evidence verification

The [original-file manifest](evidence/dinner_raw_cue_run05/raw_observation_evidence_manifest_v1.json)
pins 16 files, including all six PNGs. CPU inspection checked their original
bytes/SHA256 and cross-checked the pair metadata against the sampling receipt.
The manifest SHA256 is
`79d14f539c4fb63c0ae65c3d28e22472fb61cf6bbed20f2ab8a7bc64785bb01c`;
the sampling receipt SHA256 is
`b0dbd80501ee7afdae14cf30d17ff697ced7ade8541b8dc10fbf5866b49c6f5d`.
Full-video/result auditing is separate; this document's visual judgment is
limited to these six raw images and their saved camera/projection metadata.
