# Dinner v7: immersed stirring, visible handoff and useful human cleanup

The complete Pro6000 physical-GPU0 reference is
`outputs/dinner_v7_reference_run02`, seed `104710002`, source `330ca2a`.
It completed in **260 native seconds**, with **2,631 continuous frames at 10fps**
including the initial frame and three-second final hold. The whole movie
decoded without errors. This is a **scripted native reference**, with zero
model requests and zero training, rather than evidence that Qwen inferred
readiness from vision.

## The four user-reported problems

1. **Ladle above the soup.** Native geometry inspection found that the previous
   ladle's drawable frame was translated 13.55cm above its rigid-body frame.
   The old body-frame check therefore did not prove that the rendered bowl was
   immersed. V7 uses canonical work-prop frames and measures the actual drawable
   bowl against the rendered soup surface. Across 29 qualified saved samples,
   all sampled bowl vertices were submerged and the bowl centre was
   44.15–45.59mm below the surface. Actual right-wrist grasp and observed hand
   motion still gate work. Five additions each get four qualified seconds of
   stirring, followed by a separate 25-second final cooking phase.
2. **No visible completion signal.** The human now physically carries the same
   pot from the stove and releases it on the serving counter after cooking.
   This persistent location change is the completion/handoff cue. Only then can
   the robot carry that pot to the dining table. No READY, cooking-progress,
   current-action or evaluator-success text is supplied in the proposed model
   images. The static mission does not explicitly tell the model that the pot
   is currently ready.
3. **Idle human after cooking.** After the handoff, the person carries the used
   knife and cutting board to separate sink-side cleanup supports. This is
   actual native grasp, travel, release and support, not a timer or an object
   teleport. The person also fetched one refrigerator ingredient and delivered
   three table-setting items during the meal preparation.
4. **Frozen walking poses.** The human uses Habitat's existing walking motion;
   Spot uses an authored diagonal trot fitted through native forward
   kinematics. Joint phase follows actual distance travelled, with bounded
   turns and turn-before-translation. Saved frames show different strides and
   leg bends for both actors. This is authored kinematic walking, not a learned
   balance controller or a foot-contact certification.

## What to watch

Local full movie: `build/dinner-reference/v7-motion/run02/dinner_v7_actual.mp4`.
Downloads: `hri-dinner-v7-visual-handoff-walking-20261201-v1.mp4`.
Nothing is cut or sped up.

| Movie time | Visible event |
| --- | --- |
| 0:07–0:14 | Human and Spot walking with changing leg poses |
| Around 1:20 | First ingredient's immersed stirring |
| 3:27–3:52 | Separate final cooking/stirring interval |
| 3:52–3:55 | Human carries the pot from stove to serving counter |
| 3:55–4:04 | Human returns the knife and board to the sink side |
| Through 4:20 | Spot finishes delivering the same pot to the dining table |

The fixed kitchen source makes the pot's serving-counter location visible in
the inspected post-handoff raw frame. The before/after folder names are
operator sampling labels, not text supplied to a model. Some tool closeups are
still forearm-occluded. Neither one inspected frame nor a successful scripted
transport establishes model perception accuracy.

## Public images and private execution evidence

The proposed observation remains **three same-tick images**: bird, human and
robot. Bird is now a declared composite of the original global overview and a
fixed kitchen source, so there are **four native policy-camera sources**.
The kitchen camera is selected once from public setup geometry; it does not
track readiness, the pot or a private future plan. Original source images,
both actual camera matrices and fixed panel transforms are retained. The
composite does not pretend to have a single projection matrix.

The public-input samples contain a static mission, the complete static
14-action catalog, and no dynamic state text. Operator-only stove/hand detail
sources are excluded. The video adds a static mission and clock; it does not
add current goal progress or action advice. A V7 model adapter and evaluation
protocol remain pending. Historical Qwen v4 scores retain their original
conditions and are not scores for this new scenario.

There are 13 ordinary payload IDs plus two separately bound cleanup IDs:
15 goal objects and 16 interactable objects including the ladle. The final
audit observes all five ingredients processed, the same pot delivered, eight
dining objects supported and unheld, both cleanup tools at their supports,
both actors empty handed and source containers closed.

## Evidence and limits

[Result](evidence/dinner_v7_reference_run02/actual/result.json),
[events](evidence/dinner_v7_reference_run02/actual/events.json),
[stir samples](evidence/dinner_v7_reference_run02/actual/stirring_audit.json),
[knife samples](evidence/dinner_v7_reference_run02/actual/chop_motion_audit.json),
[physical handoff](evidence/dinner_v7_reference_run02/actual/serving_handoff_audit.json),
[walking samples](evidence/dinner_v7_reference_run02/actual/locomotion_audit.json)
and [full decode](evidence/dinner_v7_reference_run02/actual/video_decode_v1.json)
are preserved. Raw PNGs and the full movie remain external/local artifacts;
their selected source metadata is retained with the evidence.

The [corrected independent JSON audit](evidence/dinner_v7_reference_run02/actual/independent_v7_json_audit_v2.json)
passes **9/9 checks** against the original native output. The boundary classifier's
11 focused CPU tests pass; rendering/readability and physical-contact limits
remain separate from this saved-data audit.
The final scenario-resource checks also pass (nine tests). The full 673-test
suite passed before these final checker/resource changes; it is not relabeled
as a larger full-suite run.

The first strict checker report is preserved even though it rejected an
identical zero-dt initial knife observation saved twice by two recorder
boundaries. That duplicate is not valid motion or credited work. The corrected
checker and a separate receipt distinguish this single initial duplicate from
subsequent required positive-dt motion; the original run is not rerun or edited.

There were two V7 engineering attempts, not two human strategies: run01 stopped
at its first walking step because an SDK matrix alias changed the authoritative
path root; run02 used isolated matrix copies and completed. A separate V6
geometry-only probe diagnosed the ladle frame. All consumed seeds, failures,
owned-environment cleanup and original freezes are retained.

Only authored human policy03 has a complete V7 reference. Broad
`native_ready=false` remains: other policies, complete collision/contact and
transport-clearance checks, rights review and the new model protocol are still
pending. Walking looks less frozen, but tight routes around chairs/islands,
one-handed heavy-pot carrying and turning/contact realism need further work.
Cutting, heat and liquid behaviour are semantic/authored abstractions.
