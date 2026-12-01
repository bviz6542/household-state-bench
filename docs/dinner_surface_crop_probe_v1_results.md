# Dinner fixed-center crop: four selected physical-cue queries

**Follow-up:** the subsequent [native-v3 action episode](dinner_native_crop_v3_pilot_v1_results.md)
also completed 0/1 tasks with the same 64 actions as v2. The observation-query
result below remains separate from that task result.

The frozen Qwen27B answered **PIECES_VISIBLE, SMOOTH_SURFACE,
PIECES_VISIBLE, SMOOTH_SURFACE** after a fixed crop of existing stove pixels.
All four requests returned verified responses, with no format, unknown or
infrastructure errors. The original uncropped condition had answered
SMOOTH_SURFACE four times. These are physical-surface questions, not action
decisions, task successes or training updates.

| Fixed case | Frozen nonblind assistant reference | Original surface probe | Fixed-center crop |
| --- | --- | --- | --- |
| 01, scripted selected frame | PIECES_VISIBLE | SMOOTH_SURFACE | PIECES_VISIBLE |
| 02, same scene paired frame | SMOOTH_SURFACE | SMOOTH_SURFACE | SMOOTH_SURFACE |
| 03, actual pilot decision 0050 | PIECES_VISIBLE | SMOOTH_SURFACE | PIECES_VISIBLE |
| 04, same episode decision 0051 | SMOOTH_SURFACE | SMOOTH_SURFACE | SMOOTH_SURFACE |

Agreement with these references changed from 2/4 to 4/4 on this selected set.
There are **two same-scene pairs**, not four independent situations. References
are qualitative assistant judgments, explicitly nonblind to source phases and
prior results, not blinded human ground truth. Root reviewed all four derived
bird images and all four actual processor previews before these queries.
The prior independent assistant reviewed the original images, not the derived
crop images. No broader visual accuracy or generalization estimate follows.

## What changed

The [prospective plan](../configs/dinner_surface_crop_probe_v1.plan.json) was
unchanged at execution. From the original public, setup-fixed 600×600 stove
source, use center box `[200,200,400,400]`, resize to 600×600 with LANCZOS, and
replace only the right pane of the 1200×800 composite. Outside-pane pixels and
human/robot PNG bytes remain identical. Original native camera matrices,
source metadata and PNG hashes are preserved separately; the display affine
is explicit. No camera is moved, and no readiness, object tracking, colour
search, selected policy or future action chooses the crop.

The checkpoint, three-image order, physical question, label order and 32-token
greedy nonthinking generation are the same as the original surface probe.
No goal, action list, history, ACK, source path, time, ready flag, native state
or reference is sent as model text. Actual responses verify all three image
groups and the exact three wire-image SHA values. Every response finished with
`stop`; no output repair or retry occurred.

The unchanged verified runtime's actual CPU image processor produced
1216×800 bird inputs for all four cases. Its patch tensor was inverted for
pre-query visual QA; this loads no model weights. The raw report is preserved
as `PIXELS_EXPORTED_REVIEW_PENDING`, with a separate root review receipt rather
than a rewritten raw result. Both verifier and inverse helper source hashes,
all four metadata hashes, all twelve input PNGs and all twelve preview PNGs
were pinned at launch.

## Evidence and execution

Actual output: `outputs/dinner_surface_crop_probe_v1` on Pro6000 physical GPU0.
The controller held the shared kernel flock across its owned model server.
Controller 3923042 and server 3923047 were confirmed absent after completion;
final cleanup has no errors and the kernel lock was checked free. No native
worker, native seed, task trial or optimizer was started. The separate
execution-binding receipt identifies the PROBE_ONLY crop condition even though
the unchanged original four-query runtime supplies its generic launch schema.

The [29 original records and SHA manifest](evidence/dinner_surface_crop_probe_v1/actual/SHA256_MANIFEST.json)
include requests' external hashes, all four raw responses, source freeze,
actual server counts of 4 requests/0 errors, processor bindings and cleanup.
Full requests containing base64 images remain external. The
[paired comparison](evidence/dinner_surface_crop_probe_v1/selected_pair_comparison.json)
is a separate posthoc descriptive file, not a change to raw answers.

| Frozen artifact | SHA256 |
| --- | --- |
| Crop plan | `8f5c837fcfc7c5da8a617754b8e68d5d8eee09b4dcc9c5016565b5416e14b27d` |
| New annotations | `b13c858b5233768c40af2d6d1630f58982a075d1feb1b4e74080b4508065e782` |
| Actual crop summary | `c2e2b9200c6892d90dce14a281df99efaa5007226fc66cfd0ed86502b162c3ed` |
| Actual raw processor report | `dd35b4c44ab9147d5e874fe582b96ece24af12271aeb0d5e9e81cc1518c03457` |
| Separate processor review | `f491cddc058cd068a68b555244bd19574a00de440e84df793ca1f543a98f6e55` |

## Interpretation and next test

The changed answers show that the original selected-frame result depends on
image composition under this question. Cropping reallocates existing pixels
and removes surrounding context, so this does not isolate resolution alone.
It also does not establish why the original action policy waited: a direct
physical question differs from spontaneous task reasoning, and shorter ACK
memory and action selection remain separate possible problems.

Dinner still has one actual action-policy episode: 64 decisions, 60 WAITs and
0/1 task success. The original and crop surface probes add four questions each,
not eight task trials or action decisions. All these frozen-model experiments
have zero learning updates. The next test is an explicitly versioned native
input with the same fixed crop and otherwise unchanged task, human policy,
action catalog, memory and budget; until that runs, no task improvement is
claimed.
