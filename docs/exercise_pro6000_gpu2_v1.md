# Explicit temporary Exercise GPU2 route

The user's direct instruction authorizes physical GPU2 until revoked. The
`pro6000_exercise_gpu2_v1` profile is opt-in for Exercise only. Missing profile
continues the existing GPU0 route, CLI arguments, owner and lifetime lock.
No running GPU0 task is changed, adopted, stopped or used by this route.

The fixed physical GPU2 UUID is
`GPU-74dbc330-da69-2693-0d8c-f9776046f6d8`. Model and native processes receive
that single UUID as CUDA_VISIBLE_DEVICES. The model remains logical cuda:0,
with one visible device and unchanged BF16 inference. Its actual Torch2.10
device-properties UUID must match; exact UUID text or16 explicit bytes are
accepted, including the `_CUuuid.bytes` uint8 list. Missing identity is fatal.
No UUID is guessed from a name, environment string or a substring of a repr.

The parent holds `pro6000_gpu2.lock` across both children and their closure;
only `gpu2_current_owner.json` is updated. Existing admission memory bounds,
source/main pins, owned-process checks, cleanup, global seed ledger and no-retry
rules remain. Group and worker plans must have the same explicit profile,
fixed UUID, GPU2 lock and pinned mapping proof. The server receives an explicit
matching `--gpu-profile`; GPU0 default gets no new server arguments.

The native stack retains CPU computation. Native code does not add Torch CUDA
queries or a CUDA computation context. CUDA logical zero and EGL device
selection are separate facts. Before a GPU2 plan is accepted, a separately
reviewed driver-query proof must identify logical CUDA0 and the EGL CUDA-device
attribute as the same physical GPU2. The current proposed mapping is
Habitat gpu_device_id0 under UUID visibility; a different actual observation
is a rejection, not permission to assume that ordinal0 or2 is equivalent.
The proof's path and exact SHA are frozen in both plans, and the adapter records
its actual process visibility and actual configured Habitat device ID.

Required normalized proof status is
`GPU2_UUID_LOGICAL0_EGL0_MAPPING_PASS_NO_CONTEXT`, with physical_gpu2,
gpu_uuid and cuda_visible_devices equal to the fixed UUID,
torch_logical_device0, habitat_gpu_device_id0, egl_cuda_device_nv0,
egl_matched_physical_gpu2 true and context_or_simulator_created false.
The normalized proof must link the actual no-context raw driver evidence; it
cannot be generated from this document or from the CPU test's fake values.

This change creates no scene, seed reservation, download, runtime installation,
model load, Native environment or performance result. Existing V14 task inputs,
goals and motors remain unchanged. Source CPU boundaries use fake GPU/proof
objects only. Actual driver qualification and fresh scripted reference/Qwen
execution remain separate pending operator steps.
