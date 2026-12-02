# Workspace r3: event discriminator naming only

The r2 run passed fixed80 ENTRY planning/restoration and reached tick80/native8s,
then failed when `start_work_measurement` called an event with both a positional
log discriminator and `kind=prepare_laptop`. The old `event(self, kind, **fields)`
signature assigned the same parameter twice. That actual source, seed105010012,
raw video and failure are preserved.

The new base signature is `event(self, event_type, **fields)`. Only the event
row's existing `type` discriminator uses this renamed parameter. All callers,
work `kind` payloads, timestamps, ID/measurement fields and ACK meanings remain
unchanged. Three base calls and two full-transition calls carry a positional
discriminator plus work-kind payload; the new signature supports all five.
No runtime admission, motion resolution, sensor keepalive, pose/support/reach,
lease/restoration/clock predicate, task goal or deadline changes.

New `workspace_useframe_v3_r3.py` and `run_workspace_useframe_v3_r3.py` preserve the
r2 controller body and exact controls except prospective version/path names.
Kind/scope are `workspace_useframe_v3_r3_run` / `workspace_useframe_v3_r3_source`.
ROOT deploys this changed base only into a fresh `workspace-useframe-v3-r3`
task root (optional pinned suffix); old Pro v3/r2 roots are immutable. Both arms
use the same fixed80/180native-second/64-choice runtime and public protocol.
The single new CPU regression executes the work-measurement logging boundary
with explicit numeric SDK-free fixtures; no old tests or native run is repeated.
New actual reference/video/current terminal and owned exit remain pending.
