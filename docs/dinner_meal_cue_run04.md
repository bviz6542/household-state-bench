# Dinner same-pot visual helper: native compatibility check

The new explicit meal-stage helper completed the same primary-policy scripted
workflow on Pro6000 GPU0. This establishes native execution compatibility, **not
that a model can see or interpret cooking completion**. Dinner model calls and
training remain zero.

The preserved [result](evidence/dinner_meal_cue_run04/result.json) records
seed104620007, 79.8 native seconds, three washed/chopped/added ingredients,
the same pot carried by Spot and eight currently supported dining objects.
The [independent audit](evidence/dinner_meal_cue_run04/independent_audit.json)
passed all ten existing checks and decoded all 829 frames. The owned environment
closed and the actual child PID3767137 exited.

The helper now receives explicit `cooking_started`, `meal_ready` and successful
pot-delivery event boundaries. Its final runner-only audit reports `served`,
the same pot ID383, the same four decorative IDs384–387 and the prepared local
food offsets. The original v3 steam implementation and recipe timings remain.
This is an authored appearance change, not heat, fluid or contact simulation.
The audit records intended offsets; it is not an independent measurement of
every rendered prop transform.

**Readability remains unvalidated.** The recorder saves a raw cooking triplet,
but no raw triplet immediately after readiness. No independent same-camera
before/after review has established that the small pot is visible through the
hood and across changing human tracking views. A successful task/video decode
does not pass this observation gate. The next bounded check must save actual
raw pre/post triplets, inspect the fixed bird framing and relevant occlusion,
and verify the cue without viewer progress overlays or readiness captions.

This is one additional primary-policy full reference, not a new human strategy.
Through run04 there are seven engineering native attempts: one setup, four full
primary-policy references and two intentional 25-second camera probes. No
other human policy or generalization is established. `native_ready=false`
and the prior archived sources/videos remain unchanged.

Eight original result/audit/freeze/event/cleanup/scope files are pinned by the
[evidence manifest](evidence/dinner_meal_cue_run04/cue_evidence_manifest_v1.json).
The complete new movie stays external at
`outputs/dinner_v4_meal_cue_run04/dinner_reference.mp4`, SHA256
`6d8ec5553e64a1d500fa8ba349f9858cab38e6a02a3de7adca379997afd8f9e07`.
The existing downloaded run03 movie remains the previously inspected reference;
it is not silently replaced by this compatibility check.
