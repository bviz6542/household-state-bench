# Dinner surface probe v1: all four answers were SMOOTH_SURFACE

The frozen Qwen27B model returned **`SMOOTH_SURFACE` for all four fixed inputs**.
All four responses passed the exact-label format rule; inference errors, unknown
answers and output repairs were zero. These are four observation questions,
**zero new task trials**, zero native seed claims and zero training updates.

| Anonymous case | Operator-only source | Pre-query assistant reference | Actual answer |
| --- | --- | --- | --- |
| case01 | Scripted run08, before-ready v2 composite | PIECES_VISIBLE | SMOOTH_SURFACE |
| case02 | Scripted run08, after-ready v2 composite | SMOOTH_SURFACE | SMOOTH_SURFACE |
| case03 | Actual pilot decision 50, 59.2 s | PIECES_VISIBLE | SMOOTH_SURFACE |
| case04 | Actual pilot decision 51, 60.2 s | SMOOTH_SURFACE | SMOOTH_SURFACE |

The references were frozen before these requests and hash-bound to the exact
images. Root and another assistant directly inspected the selected composites,
knowing source phases and previous task outcomes. This is a **non-blind
qualitative assistant reference, not human GT**. Two same-scene before/after
pairs are not four independent situations. Agreement with those references is
2/4; always answering SMOOTH_SURFACE gives the same agreement. This is not a
general visual-accuracy estimate.

## What the model received

Each request used the exact saved bird composite, human PNG and robot PNG,
followed by one fixed physical question about the pot's orange surface in the
right stove pane. The [prospective plan](../configs/dinner_surface_probe_v1.plan.json)
and [pre-query annotations](../configs/dinner_surface_probe_v1.annotations.json)
were frozen before loading the owned endpoint. Goal, recipe, action list, own
ACK history, source paths, phase names, readiness state and reference labels
were not in model text. Existing image labels stayed as originally captured.

Generation used the same pinned checkpoint/runtime, greedy non-thinking mode,
the same image pixel budget and **32 output tokens**. All four actual prompt
token streams contained exactly three image groups, all image hashes matched,
and all completions stopped normally. There was no retry, fence stripping or
answer normalization beyond trimming outer whitespace. This question/output
contract differs from the original 192-token robot-action contract.

## Consequence for the task failure

The [actual Dinner episode](dinner_qwen_pilot_v1_results.md) selected WAIT thirteen
times after cooking was recorded ready. This probe does **not** establish that
those choices were purely a collaboration/planning failure: under an explicit
physical question, Qwen still did not distinguish the two selected images with
visible coloured pieces from the smooth-surface images according to the frozen
assistant rubric. Resolution, salience, image/label grounding, wording and the
changed question context remain possible factors.

The 24-pixel geometric camera gate and assistant readability review were useful
engineering checks; they were never a guarantee of target-model recognition.
A next diagnostic should change one factor only: a constant central stove crop
defined from the public fixed-camera center, applied identically before/after.
Keep source pixels, raw images, transforms and the new condition explicit. Do
not change the people, goal, reward or food state, overwrite this baseline or
present a cropped composite as the original v2 input. No crop-query result is
claimed here.

## Actual evidence and cleanup

[The original summary](evidence/dinner_surface_probe_v1/summary.json) records four
completed responses, no errors and no task scoring. All 19 transferred original
files were checked for byte count and SHA256. Git preserves original responses,
input bindings, source freeze, cleanup and [the manifest](evidence/dinner_surface_probe_v1/SHA256_MANIFEST.json);
the four full image-bearing request payloads remain external with hashes.
The [reference comparison](evidence/dinner_surface_probe_v1/assistant_reference_comparison.json)
is a separate post-query sidecar and does not rewrite the raw answers.

Parent `3887604` and owned server `3887641` were actually absent afterward.
Final cleanup recorded no errors and both owned handles exited before unlocking.
The shared GPU0 kernel lock was available at inspection; the next group must
check the current owner again. No unrelated process was signalled.

- Summary SHA256: `d2c04f5f3c14c5a4a5688e36208f87d3db29283e02b2fee6c53320d16435bedf`
- Launch freeze: `451eb98d4cdf273308fd8163fa66055fed924df4003e6a9ab4dc71a4e06741b9`
- Final cleanup: `4f15d92af79509fc90ecf4a9e132b63b82a7cd588c031d2f8df185aa7e25c5c8`
