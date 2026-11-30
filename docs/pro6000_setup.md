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
