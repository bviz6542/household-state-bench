# Dinner Qwen v2: fixed composite and bounded native evaluation

The [first actual episode is complete](dinner_qwen_pilot_v1_results.md): 64 model
responses, 0/1 task completion at the decision limit, and zero training. The
contract below describes that frozen run, not just a proposed integration.

V2 supplies **three model images from four native camera sources**. The first
image is a fixed 1200×800 composite: the whole-house overview is resized to
600×450 at `(0,175)` and a separate 600×600 stove image stays unscaled at
`(600,100)`. Neither panel covers the other. Only the literal labels `overview`
and `stove` are added around the panels; current native object/region IDs are
drawn on the overview. This is explicitly identity-position assistance, not
pure RGB or an occlusion-certified state representation.

Raw bird, human, robot and stove PNGs, four actual camera matrices, equal capture
times, source hashes, panel transforms and composite hash are stored separately.
There is no single world-camera matrix for the composite. The fixed stove target
never follows readiness, human intent or the transported pot. Goal progress,
READY labels, private human order, dynamic candidate masks and GT actions are
excluded from the request. V1 is preserved as a separate authoring snapshot.

## Input QA before the first request

The exact [run08 reference pair](dinner_stove_closeup_run07_08.md) was used for
camera-only examples. Its empty illustrative ACK prefix is not a replay of an
actual Qwen decision or a task trial. Both composites were inspected, then the
actual pinned image processor was run on CPU without loading model weights.
Its Qwen2VL patch tensor was inverted, normalization undone and RGB rounded for
inspection. The processed bird size was **1216×800** in both examples. Root and
an independent assistant could distinguish three coloured soup pieces before
from the smooth orange surface afterward in those previews. This is non-blind
qualitative QA, not model recognition accuracy or a complete-observability claim.

The processor source SHA also matched a CPU import under the actual server's
scrubbed environment, Torch 2.7.1+cu128 and Transformers 5.5.4. The camera gate
binds that receipt, the two processor previews and the decoded native reference
audit. It does not change the suite-wide `native_ready=false` release status.

## Execution contract

One fresh episode uses private human policy `private_dinner_priority_01`, seed
`104630001`, a 64-decision limit and 500 actual native-world seconds. The complete
twelve-action list stays static. Invalid/rejected choices consume one nominal
0.1-second control step; actual simulator times are logged. WAIT completes at
least one native second while the person continues working. Inference pauses
native time, with clock assertions before capture and after the response.

`DinnerNativeModelLoop` freezes the full completed own-ACK prefix before raw
capture. Only its saved prefix may supply the last eight ACKs to the client,
including a hash/count/frame/event-prefix boundary. The raw model line reaches
the strict dispatcher without repair or scripted fallback. Runtime guards check
fresh fridge sources, cupboard sources, native ownership and same-pot readiness;
they do not filter the model's menu. Robot completion uses the dispatcher bridge
once, after the native proof gate. Human scheduling remains independent.

The parent owns the common physical-GPU0 flock across its one model server and
native worker. Exact PID/start-tick/argv, direct parenthood and the inherited lock
device/inode are checked. A separate FD must observe the kernel lock as blocked.
No process is adopted. Cleanup retains the parent lock until both owned children
actually exit, including after an interrupted cleanup; errors remain recorded.
Other GPU jobs and GPUs 1+ are untouched. There is no idle-only admission rule.

## Result accounting

Runtime receipts, not immutable protocol authoring counters, establish whether
a query occurred. The first live inspection confirmed 13 actual responses and
three accepted ingredient deliveries, followed by WAIT choices; it was still
running and was not counted as a failed/completed task then. The final result
report now records the bounded failure and completed native/video/cleanup checks.
A saved request alone is not a completed generation.

`run_dinner_qwen_worker.py` audits source snapshots, response/dispatch counts,
three-image/four-source inputs, native clock attestations, complete video decode
and environment closure. A normal decision/time limit is a bounded task failure;
missing responses, source drift, failed native proof or cleanup are infrastructure
errors. An in-flight action at a terminal cutoff stays explicit and receives no
fabricated success ACK. Optimizer/SFT/RL updates remain zero.

This single authored example cannot establish benchmark-level performance,
causal improvement, generalization to humans or learned collaboration.
