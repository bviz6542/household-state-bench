# Full bar transport through the storage turn lane

The four-exercise session still requires deadlift, curl, goblet squat, yoga,
recovery breaks and final cleanup. Either partner can supply or clear equipment.
Robot and human use leases prevent an unfinished exercise from being cleared.
The public mission, eleven commands, human policies and source motion are unchanged.

Reference 107320005 on main `85cbb99` passed the V7 setup's fifteen stage-support
rays and twelve bar-envelope edges, then stopped at tick64 / 6.4 native seconds.
During the held turn at base XZ[-5.55,-4.95], a bar corner hit stage0 at
[-5.303920,0.650262,-6.381669]. This is an incomplete native reference with zero
model calls, not a Qwen failure. Its final-position checks did not certify the
space swept during a turn. The original failed files and consumed seed remain.

V6 uses the original storage robot approach XZ[-5.5,-4.7] as one shared turnpoint.
Source-heading native translation reaches that lane and point. The original
bounded face primitive follows an explicit north-side reciprocal arc; target-
heading native translation then reaches the original destination. Spot's native
base translates without changing yaw, including lateral or backward segments.
The return's final zero-length leg checks the actual endpoint without inventing
movement or time. The prior V4 supply turn used the same storage point, but that
older observation does not validate this new path or its return direction.

Every movement retains the exact held native ID, measured attachment, arm
readbacks, original full2.2m sampled sweep, native straight-leg checks and current
partner/body guards. A blocked partner causes a wait at the same route and phase.
No object pose is set by this new controller, and no asset, fixture, goal,
support height or obstacle is changed. Actual translations are capped at
min(nominal control interval, previous measured native interval) metres for the
declared1m/s speed. Four active native seconds bound the turn; partner waits
remain included in the overall unchanged600-native-second deadline.

The controller records all eight current body/root corners and their analytic
turn envelope. Those commands and bounds are not collider, force, foot-contact
or continuous-volume collision proofs. The original native sampled sweep still
decides whether each executed interval is accepted.

Twelve new CPU cases and independent source review passed. Their unchanged raw
receipts are in `docs/evidence/exercise_bar_lane_v6/`. These are explicit CPU
fixtures, not simulator episodes. The worker selects Runtime/QwenV6 with WorldV4,
layoutV7 and NativeSessionRetargetV6. Whole-session native and Qwen validation
remain pending; do not substitute old three-activity videos or report a new
success before the complete current-state, owned-exit and uncut-video checks.
