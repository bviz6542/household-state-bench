# Fixed-center stove crop: prospective diagnostic only

**Execution note:** the immutable prospective plan was subsequently used for
[four actual physical queries](dinner_surface_crop_probe_v1_results.md).
All four answers matched the frozen nonblind assistant references; no native
task or training was added. The original preparation-only plan and counters
below remain preserved as pre-query records.

This plan changes one image transform while keeping the original four selected
cases, physical question, labels, frozen checkpoint and 32-token greedy decoding.
It makes **zero model requests, native rollouts, task trials or training steps**.
The [new plan](../configs/dinner_surface_crop_probe_v1.plan.json) and
`dinner_stove_crop.build_crop_probe_sample(out, original_sample)` prepare fresh
PROBE_ONLY packets. They do not create a native-model v3 or modify/re-run the
original surface probe, its plan, annotations, source metadata or PNGs.

The transform is fixed before future queries: take the 600×600 stove source's
center box **[200,200,400,400]**, resize that 200×200 region to 600×600 using
LANCZOS, and replace only the original bird composite's right pane at
**[600,100,600,600]** (x,y,width,height). The public rule is the center of the
setup-fixed camera whose target projects to image center. It does not search
for colours, objects, processing states, readiness, selected policy or future
human actions. No per-case adjustment is permitted.

Left-overview pixels and every pixel outside the right pane remain unchanged.
Human/robot PNG bytes remain unchanged. The question is exactly the original
physical-surface question; no goal, action list, history, ACK, time, native fact,
stage/readiness or reference label is added to model text. Original source
labels are retained without new visual answers or overlays.

The original 600×600 right pane was a pixel-preserved native stove source.
Preparation validates its RGB-pixel SHA against the original metadata before
cropping. Some saved actual-pilot packets retain only the three selected PNGs;
their native stove PNG's declared byte hash is preserved, but its bytes are
not invented. The extracted `source_stove_pane.png` is a derived re-encoding,
explicitly **not** the original native PNG. When the native PNG is available,
its byte hash is also checked. Original metadata and all four native camera/
source-hash declarations are archived separately from derived image metadata.

The new sample schema is `dinner_stove_center_crop_probe_sample_v1`, with
`native_input_protocol_version:null`, a PROBE_ONLY status, original/derived
hashes, crop box, resize kernel, output pane and display affine. It never
pretends the crop has an unchanged native camera projection or is the original
v2 input. The native-stove-pixel to derived-canvas affine is
`[[3,0,0],[0,3,-500],[0,0,1]]`. This is a display transform, not a new simulated
camera. The module sends no request and must not be used as a task-policy input.

The four packets are at the external local path
`build/dinner-reference/surface-crop-v1/case01` through `case04`; the preparation
receipt pins the new plan and confirms original-file and tracking-byte
preservation. The cases remain the same two same-scene pairs: scripted run08
camera replay and actual pilot decisions 0050/0051. Original nonblind assistant
references are reused unchanged as PIECES_VISIBLE/SMOOTH_SURFACE/
PIECES_VISIBLE/SMOOTH_SURFACE, with their prior annotation hash retained.
They are not blinded human ground truth, and knowledge of earlier outcomes is
explicit. No crop-response result is registered here.

The separate CPU-prepared entry point is now
`scripts/run_dinner_surface_crop_probe.py`, with the strict packet verifier in
`dinner_surface_crop_probe`. It reconstructs the whole derived image from the
preserved original and fixed crop, and verifies original stove RGB, native
camera declarations and unchanged tracking PNGs. It reuses the original reviewed
runtime/server/flock/response/exit-wait group unchanged on port 8851; original
module globals and original surface inputs are not modified. A separate frozen
crop execution binding identifies these as PROBE_ONLY packets. Source support
does not mean this prospective crop plan has been executed.

Its unique config schema is `dinner_surface_crop_probe_run_config_v1`. Required
bindings are `plan`/`plan_sha256`, NEW `annotations`/`annotations_sha256`,
`previous_plan`, `previous_annotations`, `base_config`/`base_config_sha256`,
`processor_preview`/`processor_preview_sha256`, and mandatory
`processor_raw_report`/`processor_raw_report_sha256`. Include all declared
`source_pins`, bounded readiness/startup/query timeouts, and a fresh `output` and
`tag` beginning with `dinner_surface_crop_probe_`. The operator review is a
separate `dinner_surface_crop_processor_qa_v1` PASS receipt. The raw report keeps
its original `PIXELS_EXPORTED_REVIEW_PENDING` status. Point the raw-report path
at its external processor-output directory with the twelve preview PNGs; the
small published report copy alone is not that directory. Both verifier scripts,
raw report, preview pixels and the review's source/image links are pinned.

Before any future four queries, root must freeze new crop annotations, packet
hashes and the actual processor/direct-view review. The original surface runner
must not be silently relaxed or rerun. Report format, unknown and infrastructure
errors separately, without repair or retries. The plan's original prospective
status remains its immutable authoring snapshot.

This inspects pixel allocation and salience of existing information. Cropping
also removes surrounding visual context; it is not a pure change in spatial
resolution with all context preserved. The small paired selection cannot show
generic visual accuracy or causal cooperation improvement. Correct direct
surface answers would not prove spontaneous tracking in the original action
policy, and this preparation supplies no RL or task-success result.
