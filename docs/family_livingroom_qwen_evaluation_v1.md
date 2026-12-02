# Current living-room family task: first Qwen27B evaluation entry

This is a **CPU-implemented, not-yet-executed** inference bridge for the current
R19/private05 family task. It is not another result from the earlier29-action
family pilots. A separate ROOT-owned prospective plan and inherited Pro6000
GPU0 group are required before any environment or model execution.

The existing task retains the same four bags, twelve items, coffee-table layout,
one work-bag slot, one waiting-bag slot, two item slots, authored motions and
five-second packing/two-second finishing. The same private05 human preference
may transport, pack, finish or deliver; it is never a model observation. This
first evaluation does not establish coverage of other human policies or all
physical actions. The previously observed human pickup/body-reach failures
remain runtime interruptions, with no fallback or tolerance change.

## Input and generation

The bridge reuses `family_livingroom_inputs.LocalLivingroomQwen` and the existing
frozen27B loopback API. Each request saves exactly the current bird/human/robot
PNG triplet, static public mission and all33 action strings, plus the last eight
own action/ACK records. Current projected identity/region labels assist birdview
grounding. The cameras are external tracking views, not optical eye sensors.
Private future choices, current semantic packing/slot ledgers, readiness flags,
reference progress, evaluator state and candidate masks are not supplied.

Generation remains greedy, thinking disabled and maximum192 suffix tokens.
There is no output repair, command extraction or hardmask. The unmodified server
response retains prompt/suffix IDs, raw text, processor metadata and finish
reason; an additional small receipt copies the original suffix IDs without
claiming independent tokenization, logits, argmax or image-encoder verification.

The only public-prompt addition is the frozen evaluation budget:64model choices
and the **same1200-native-second horizon as the actual R19 reference plan**.
After64choices, literal one-second waits continue with the same human controller
until the current joint goal or horizon. These are explicitly logged passive
tail intervals and are never model samples or fake feedback. Any completion
after the last model query is marked separately. WAIT, malformed output and
precondition rejection use the existing ten-native-interval wait semantics;
actual elapsed native time is recorded rather than assuming12000exact ticks.
Inference pauses native time. A failed/timed-out request causes no retry,
further simulation interval or terminal finish request; uncertain server work
remains conservatively marked in flight for ROOT to handle.

## Unchanged runtime and exact-source scope

The new driver inherits R19 physical transport, human policy dispatch, grasp,
table placement, packing, release, support/ID checks, raw capture and viewer.
The new bounded loop uses the same R19 per-tick ordering. It separates expected
deadline incompletion from unsupported primitive/API/HTTP interruptions.
Viewer mode/title is QWEN27B/MODEL EVALUATION. The inherited filename remains
`family_livingroom_reference.mp4`; it must not be called a scripted result.

All31other original R19 source/data files stay byte-identical. The one shared
main-branch compatibility difference is `family_visualization.py`: R19 hash
`69278a28c405e541e58089c6cff182d662ec844e5c99f145b8fac17b398b9552`
versus main hash
`d7ec5c1a805f5cc6c44ec648b0ff781a4c236e684994c29af75d89f66506ba12`.
It adds only optional `camera_candidate_factory=None` and selects the existing
`camera_candidates` when omitted. R19 supplies no factory. The plan records this
one exact, default-preserving exception; it is not a new native camera proof.
The world/controller/held-placement/shared-route sources and53asset pins remain
unchanged. No global `native_ready` flag is raised.

## ROOT launch contract

`scripts/run_family_livingroom_qwen.py` validates a new
`family_livingroom_qwen_prospective_v1` plan. It binds exact R19 plan SHA
`180bde64c444fb3914cdcf690a20080d351bc785c308f99f550655c0dca4fa19`
and scoped current-terminal/owned-close consistency SHA
`24f4ccf4c3ee0273b897bf7c73e3a1d23eb44fffd08471bfb2634b938b9409db`.
Its no-execute mode performs CPU byte/link checks only; no seed is allocated.

```text
native3.9 scripts/run_family_livingroom_qwen.py \
  --plan <fresh-frozen-family-plan.json> --plan-sha <exact-SHA256> \
  --execute --group-binding <ROOT-owned-binding.json> \
  --group-binding-sha <exact-SHA256> --parent-lock-fd <inherited-FD>
```

ROOT owns the server/native lifetime flock and new seed reservation. The worker
verifies the direct parent and server PID/start tick/argv, exact loopback endpoint,
GPU0 identity and inherited lock device/inode. A separately opened lock probe
must be blocked. It never locks/unlocks/closes the inherited open description,
starts a server, allocates a seed, signals another process or adopts a process.
The new snapshot is isolated under `task_worktrees/`; the model episode output
must be inside that same snapshot's `outputs/`, never an older task output.
The two new files and original source closure are in the CPU author readiness
record; ROOT must still deploy, compile with actual Native3.9, independently
review and freeze before a single manual launch.

## Outcome authority and preservation

- `evaluation_result.json`: current-terminal versus declared native-deadline
  incompletion, actual HTTP response/accepted-decision counts, private analysis
  only progress, pre-cleanup current native state, passive tail and raw error.
- `result.json`: unchanged inherited native-reference status conventions; do not
  overwrite the original source or use its `INCOMPLETE` label as an environment
  error classification.
- `end_result.json`: after driver/environment cleanup, completed model HTTP
  responses, current terminal, actual returned environment close, HTTP-error and
  unresolved-inflight flags. ROOT must additionally observe the owned PID exit.
- An unsupported primitive, API failure, capture failure or HTTP error is
  **UNSCORED_RUNTIME_INTERRUPTION**, not a VLM task failure. An ordinary rejected
  task command remains an actual policy/feedback event and consumes native time.

The full uncut movie, raw per-tick metadata, original request/response/suffix
records, actual same-ID ACKs, current goal evidence and owned cleanup must be
preserved. A late human completion must not be described as a correct robot
stopping decision. No previous episode/seed, audit, training or model run was
repeated to author this bridge.

Ten new CPU boundary tests passed: privacy/static grammar, declared
budget/tail separation, current-state stopping, runtime-error classification,
HTTP timeout/no retry, original suffix preservation and source/output-path safety.
These use mocks, not Habitat or model inference. Independent review and actual
Native3.9 preflight remain required; no execution result is claimed here.
