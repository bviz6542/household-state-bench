# Pro6000 runtime resources

The user explicitly authorized execution on Pro6000 physical GPU0. The new
benchmark checkout is `/home/users/junwoojung/household-state-bench`; the existing
Native3.9 environment and external PARTNR data remain under
`/home/users/junwoojung/hri-proactive-poc-20261126`. No other project or GPU is
reconfigured. NHN is used only for authorized read-only resource inspection.

## Reused installed files

The Pro6000 file inventory is preserved in
`benchmark/evidence/pro6000_runtime_assets_v1/pro6000_file_inventory.json`.

| Resource | Bytes | SHA-256 prefix |
|---|---:|---|
| female_0.urdf | 48,081 | beefa71417e13ead |
| female_0.glb | 1,892,456 | 7e007a0dcb79c986 |
| female_0_motion_data_smplx.pkl | 1,192,598 | 601b8b210e00c73b |
| hab_spot_arm.urdf | 13,303 | 447dd43d83b4ceea |

Their full hashes match the NHN copies inspected through the corrected SSH
configuration. These four files therefore require no replacement or duplicate
transfer. The installed controller opens this same PKL for walking and optional
left/right hand data; it does not require a separate REACH PKL. The read-only
NHN source and static-opcode inspection is preserved alongside the Pro inventory.
This does not execute the PKL or validate a seated packing pose.

Selected benchmark object payloads are supplied by this repository;
external object metadata and the scene scaffold are staged in
`external/native_inputs_v1`, outside Git.

This inventory establishes file identity and availability. It does not create
new seated packing, hand contact, four-bag manipulation or retargeted motion.
The family task's [motion checklist](../benchmark/scenarios/family_travel_packing_v2/checklist_motion.json)
continues to distinguish those pending implementations.

## Actual component execution

The first scene/asset survey and separate 12-object initial-placement prerequisite
completed on the authorized physical GPU0. Both owned processes exited and their
environments closed. All initial-placement snaps returned true; these zero-step
checks do not establish a complete task reset, reference or Qwen result.
See [initial placement](native_initial_placement.md) for raw evidence and limits.

The native child uses the installed Python3.9 environment, with system/runtime
Python overlays removed. Existing external datasets, native libraries and EGL
configuration are reused. Source and runtime paths are frozen separately for
each authorized attempt; historical consumed attempts must not be relaunched.

## Qwen27B download and isolated runtime complete

The exact checkpoint `Qwen/Qwen3.8-27B` at revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` is stored in
`models/Qwen3.8-27B/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. All 32 files
(18 weight shards, 55,586,114,863 bytes) passed pinned LFS/Git integrity checks on Pro.
The full file size/SHA map also matches the previously verified NHN copy.

The new isolated Python is
`external/runtime_envs/qwen27b_pro6000_v1/bin/python`: Python3.12.3,
Torch2.10.0+cu128, Transformers5.24.1. Qwen3_5ForConditionalGeneration and
AutoProcessor imported on CPU with CUDA uninitialized. Existing environments
were not modified. This is a CPU environment check, not a full GPU model test.
The Torch stable build differs from the original NHN NVIDIA development build.

Small verified receipts and model metadata are preserved in
`benchmark/evidence/pro6000_qwen27b_resources_v1/`; weights remain external.
A later GPU task must hold the shared kernel lock for its entire task-group
lifetime and record its own actual loaded model/runtime.
