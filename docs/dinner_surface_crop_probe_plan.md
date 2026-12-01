# Fixed-center stove crop: prospective diagnostic only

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

Before any future four queries, a separately reviewed PROBE_ONLY request
builder/runner must support the new schema, freeze new annotations and packet
hashes, and inspect actual processor-preprocessed images. The existing original
surface probe runner must not be silently relaxed or rerun. Report format,
unknown and infrastructure errors separately, without repair or retries.

This inspects pixel allocation and salience of existing information. Cropping
also removes surrounding visual context; it is not a pure change in spatial
resolution with all context preserved. The small paired selection cannot show
generic visual accuracy or causal cooperation improvement. Correct direct
surface answers would not prove spontaneous tracking in the original action
policy, and this preparation supplies no RL or task-success result.
