# V13 failed pregrasp transport contract

V13 adds one symmetric low-level failure transition to human and robot transport
approaches. It does not move an actor to a waiting point, retract a robot arm,
change an object pose, modify reference priorities or add a model command.
The original prompt,11 commands, goals, native geometry and numerical gates
remain unchanged. V12 basket IK and V11 bar C2 handling remain in use.

A tool may fail before grasp only if both native managers are empty, the target
is still the exact unheld object at its original source, its captured4x4 native
pose is exactly unchanged, and the same actor still owns the original claim
without an exercise-use lease. The other actor must have no actual job or
active work/recovery. The original current-partner footprint must contain the
actual snapped approach endpoint, and the original route must report a real
`CurrentRouteBlocked` with a static route available. Ordinary `move(False)` is
not a failure: it also means normal incomplete travel. Static navigation
errors retain their original fatal meaning.

The new typed cancellation API clears only that exact reservation. It preserves
the source/identity/pose and the original accepted-attempt history, then records
`PHYSICAL_APPROACH_BLOCKED` as a failed macro, never a grasp/release success ACK.
The cancelled actor returns from that advance call without immediately starting
again. Existing human-first loop order lets the next normal decision inspect
newly available self-transport; it does not force a human action. Robot Qwen
receives only its own failed-tool feedback, with actual start/end and native
elapsed time, and retains the10-tick rejected-command idle and original budget.
Human failures are not inserted into robot feedback.

The common terminal wrapper waits with `pass_current=False` while a semantic
last release still has a real controller job, such as empty-hand retract.
It does not assert `no_pending_jobs` or swallow an existing failed attestation.
After all jobs drain, the unchanged fresh native terminal checks run, including
same-ID current support/position, empty hands, no claims/leases and V11 bar C2.

The closed V12 occupancy record is a geometry fixture, not a V13 execution.
Exact source-pose snapshots and cancellation semantics are tested with explicit
fake native readers. Actual cancellation followed by human water transport,
DrinkWater, final return, complete reference and Qwen remain unexecuted.
The original V12 diagnostic stop and consumed seed remain unchanged.

This is a narrow ownership-deadlock recovery, not a universal liveness proof.
A successful robot release still leaves its arm and base in place. Existing
human transport checks the other actor's current full AABB before claiming,
whereas human work start checks the root capsule route, support/reach and IK
without that full other-arm exclusion. A later physically blocked action must
still obey its original guards; no automatic parking or hidden repair is added.
