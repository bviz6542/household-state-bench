# Workspace use-frame v3: reference and Qwen share one runtime

This is a new authored profile of the existing four-movable/five-work workspace
task. Old v2 source, blocked points, seeds and raw evidence are preserved. Both
arms use `WorkspaceUseFrameWorld`, the same private adaptive policy, 180 native
seconds, original work/transport gates and the same uncut three-view recorder.
No bins, new assets, reward, training or forced unique help answer are added.

The old desk and both desk centers stay fixed. The dedicated desk's **logical
use frame** rotates by pi: its local goal and context XZ offsets negate, monitor
and dock initial yaw add pi, work focus/hand offsets rotate, and both actors
approach from negative Z. The parked western chair stays unchanged. Actor turning
while carrying retains measured object rotation through the existing grasp/yaw
mapping. There is no post-release object pose correction or required final yaw.
Original .625m offset, .04m snap, .25m radius, .2/.8/.95 facing and .12m hand gates
remain. One blocked route or actual work predicate fails and stays failed.

The previous all-five hypothetical prerequisite is not a constructor gate for
this new runtime. Each actual work admission still runs the unchanged endpoint
solver and predicates, then the existing ENTRY/WORK/EXIT/RESUME state machine.
Success needs all five genuine ACKs, current released supports and empty hands,
no job/lease/motion or pending model wait. Timers alone never ACK work.

Reference selections and Qwen use the same `export_useframe_input` raw image
triplets and static public protocol. The model sees the complete MOVE/WAIT
grammar, public mission and last eight own execution ACKs. No private human
priority, help set or future work enters the client. Invalid/currently rejected
outputs are preserved and followed by an explicit literal ten-interval wait.
There are at most 64 decisions; the tail is separately labeled passive wait.
`PublicSceneQwenClient` calls an already owned loopback server; nothing loads a
model or launches a server. Request attempts and received decisions are distinct.
The scripted reference may read privileged current semantic state; it is not an
optimal or equally informed model baseline. Actuation, goals and budgets match.

ROOT runs one episode using:

```text
native-python scripts/run_workspace_useframe_v3.py --repo TASK --plan CASE_PLAN
  --plan-sha256 SHA --parent-control CONTROL --parent-lock-fd FD --execute
```

TASK is `/home/users/junwoojung/household-state-bench/task_worktrees/workspace-useframe-v3`.
Each frozen `case_id` has a fresh `TASK/outputs/<case_id>`; reuse is refused.
The worker reads a source-reviewed case plan with mode/private_policy/runtime,
19 exact runtime-source pins, constructor-copy/profile/protocol pins, external
input hashes, installed controller sources and global unused-seed inventory.
Matched reference/Qwen cases may share the predeclared seed through a parent
reservation `{seed,parent_pid,contract_sha256,allowed_case_ids}`; each case still
has an exclusive once-only task ledger. No retries or result copying are allowed.

Parent control schema is `three_task_execution_parent_control_v1`: actual parent
PID, plan path/SHA, shared/inherited FD and shared lock path, contract SHA, actual
command, heartbeat path and planning60/restore10 limits must match the case.
The inherited FD is checked against the one global GPU0 inode and EX/NB lock.
The child never unlocks the parent's OFD, signals another process or starts
another worker. It only closes its FD after owned cleanup. The worker checks the
exact native3.9 environment, GPU0 UUID and 4GiB admission before constructing Env.
Heartbeat phases are PLANNING, RESTORING, IDLE and POLICY_REQUEST; their original
phase start timestamp is not reset by repeated FK samples. ROOT watches only its
owned child. External PID exit and actual cleanup remain parent evidence.

Every actual control interval and native ACK is preserved; Qwen and scripted
video titles differ. A runtime/policy failure remains an incomplete video and
raw result. Physical force/contact, foot planting, real OS operation and whole
pose safety remain UNVALIDATED. Source tests and grammar checks are CPU only;
the first full Habitat execution and independent video/terminal audit are still
pending. This source does not claim any task or model success.
