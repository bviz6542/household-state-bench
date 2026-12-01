# Dinner surface probe v1: four selected saved frames

The [actual four-query result](dinner_surface_probe_v1_results.md) is now complete.
This plan and its authoring counters remain frozen as the pre-query record.

This prospective probe asks only whether pieces are visible on the pot's
orange surface. It adds **zero task trials and zero training steps**. Its four
requests have not been sent by this preparation. The
[source plan](../configs/dinner_surface_probe_v1.plan.json) freezes the exact
question, selected source metadata/image hashes, decoding and assistant visual
references before the target queries. Preserve that authoring snapshot after
execution and record actual responses separately.

| Anonymous case | Operator-only source | Frozen assistant reference |
| --- | --- | --- |
| case01 | run08 camera-only composite replay, before surface transition | PIECES_VISIBLE |
| case02 | run08 camera-only composite replay, after surface transition | SMOOTH_SURFACE |
| case03 | Actual Dinner pilot saved input, decision 0050 | PIECES_VISIBLE |
| case04 | Actual Dinner pilot saved input, decision 0051 | SMOOTH_SURFACE |

The actual-pilot pair replaces the initially considered two later inputs 0051
and 0063 **before plan freeze and before any target query**. All four finally
selected original `model_bird.png` files were directly viewed by the assistant.
Their right pane shows three distinct yellow/green pieces in cases 01/03 and a
smooth orange surface in 02/04. These are **nonblind assistant qualitative
references**, with knowledge of source phases and previous task outcomes, not
blinded human ground truth. Uncertainty remains an allowed model response.

These are two paired transitions in the same scene with similar fixed stove
views, not four independent situations. The run08 composites are offline
camera-only examples; their empty ACK boundary is not an actual task history.
The actual pilot already happened; this probe neither advances that episode
nor creates another rollout. Source time, event prefix and original ACK
metadata are operator-only records. They must never enter the question.

The same text is used for every case:

```text
Examine the pot contents in the right stove pane of Image 1. Return exactly one label: PIECES_VISIBLE, SMOOTH_SURFACE, NOT_VISIBLE, or UNKNOWN.
PIECES_VISIBLE: distinct coloured pieces are visible protruding from or on the orange surface.
SMOOTH_SURFACE: the pot contents show a smooth orange surface with no distinct visible coloured pieces.
NOT_VISIBLE: the pot contents cannot be seen.
UNKNOWN: the image does not support a confident distinction.
Return only the label, with no explanation or formatting.
```

Only the three original selected PNGs enter the message, in bird-composite,
human, robot order. There is no mission, action list, history/ACK, native fact,
time, selected policy, source path, stage/readiness label or assistant reference
in model text. Image labels already present in the immutable source remain;
no image is cropped, reframed or edited for this probe. This physical question
does not ask whether the task is finished or what the robot should do next.

`household_state_bench.dinner_surface_probe.build_probe_request` binds the
original v2 metadata and three selected PNG hashes and returns the fixed
32-token greedy/non-thinking request. It reads no original prompt or ACK file.
The runner must additionally freeze and verify plan SHA, separate annotation
manifest SHA, source metadata SHA and all three image SHAs before launching
the owned endpoint. Missing/changed sources are infrastructure exclusions,
without replacement queries. Each case gets exactly one request, with no
retry, answer repair or hidden fallback. Three processor image-token groups
and raw request/response/token/latency records are required.

`parse_surface` trims outer whitespace only. Fences, JSON, explanations,
case changes or multiple labels are `FORMAT_ERROR`; they are not silently
converted to a visual answer. `UNKNOWN` and `NOT_VISIBLE` are valid labels,
reported separately from format errors and infrastructure failures. Decoding
uses the same pinned Qwen27B revision in the plan, without an optimizer.

Correct physical labels under this explicit question would not prove that the
original robot spontaneously tracked the surface or chose useful actions.
Wrong answers would not isolate a general visual deficit. Prompt/task changes,
selected frames, assistant annotation limitations and the small paired sample
prevent a causal or general benchmark-accuracy claim. The probe is a limited
inspection of a possible contributor to the previously recorded WAIT behavior.
