# Dinner model integration: CPU input boundary and native hook plan

Historical V1 preparation notes follow. The separately versioned [v2 native
integration](dinner_qwen_v2_pilot.md) is now implemented and its [first bounded
model episode](dinner_qwen_pilot_v1_results.md) is complete. Do not interpret the
pending-hook language below as the current v2 execution state.

This is **source preparation, not a Dinner model run**. The separate public
protocol/client and `dinner_model_input.export_dinner_model_input` support a
static twelve-action interface. The current cooking-cue views have not passed
readability review in the model input; the whole-task camera search failed.
The separate [run07/08 operator stove source](dinner_stove_closeup_run07_08.md)
shows the stage change, but is not yet included in the model's three images.
Neither an exported input nor CPU tests establish native/model readiness.
This CPU input layer installs no native model hooks. Separate reference changes
add camera QA only; common Family code and runtime remain unchanged.

## Implemented input boundary

The exporter accepts only a narrow `capture` with `frames`, `cameras` and
`identity_positions`. Each identity row is exactly `{key, world_point}` for a
public Dinner object or current actor. Camera records contain actual row-major
view/projection matrices and matching image dimensions, with a small explicit
geometry/provenance whitelist. Rich recorder objects, free-text labels, current
actions, progress, counts, readiness flags and human plans are not accepted.

`frame_info` requires tick, native time, frame ID, pre-query event-prefix ACK ID,
equal per-view ticks/times and an explicit paused-capture attestation. The
exporter has no simulator/clock access and cannot independently prove that the
caller captured the stated pixels. It does not step, move an actor or call a
model. Fresh output directories preserve all earlier samples.

Supply all seven fixed native furniture anchors separately: `fridge`,
`input_counter`, `sink`, `chopping_board`, `stove`, `cupboard`, `dining_table`.
Freeze them from setup geometry, not moving prop positions or human targets.
The exporter recomputes native center projections and reuses only the common
identity-label painter. It passes the seven explicitly checked names as known
IDs, avoiding the Family-only three-region whitelist without changing it.
All seven anchors must project in frame; this is **not** a visibility,
full-surface coverage, hand-contact or cooking-cue readability certificate.

The saved sample contains exact supplied PNG bytes (or lossless PNG encoding
of supplied RGB frames), a separate identity-captioned bird copy, raw human and
robot images, and hashes. `prompt.txt` is exactly the packaged v1
`neutral_prompt` bytes; there is no dynamic suffix. Metadata records
`NATIVE_CURRENT_PROJECTION_NOT_PURE_RGB`, potential occlusion, operator-only
cameras/source provenance and `model_request_sent:false`. The separate Dinner
client appends only the last eight completed own action ACKs and all twelve
static action strings. Unknown/private fields are rejected rather than silently
turned into public captions. Current projected identity labels can still expose
occluded object centers; they are explicit assistance, not pure RGB recognition.

## Minimal future native hooks

The CPU-only `DinnerActionDispatcher` now implements the twelve-action guards
and own-ACK lifecycle, with eight focused regressions and an independent review.
It emits one workflow request on acceptance, no early success ACK, and validates
native proof before completion. Use its completion bridge in place of the direct
robot workflow completion, not in addition to it. Do not enqueue its returned
transport a second time: the existing workflow event already requested it.
Treat a feedback/log sink exception as fatal; the workflow may already have
committed and retrying that completion would duplicate work. This module has
not been connected to a native model rollout.

The monolithic `_execute` currently initializes native objects, defines the
transport/work callbacks, constructs `DinnerRecorder`, then chooses scripted
robot work inside its main loop. Replace **only that robot-choice site** in a
separately versioned adapter. Keep the existing independently scheduled human
FSM, source-container opening/closing, ownership claims, same-ID grasp, native
release/support checks, verified work commits and final native audit.

1. At an idle robot decision boundary, run current human scheduling as usual,
   pause native time, freeze a copy of the full completed own robot ACK prefix
   **before capture**, capture all three raw views once, and read equal per-view
   tick/time attestations. Expose a narrow raw-capture API separately from
   `DinnerRecorder.capture`, which currently returns the viewer composition.
   Explicitly strip richer camera/label fields before passing the exporter.
   Never use the composed movie, readiness-triggered QA phase names or final
   goal screenshots as observations. Record the clock before capture/inference
   and assert it has not advanced afterward. Pass the full frozen list as the
   exporter's required `own_ack_prefix` keyword and the client's feedback
   argument. The saved `own_ack_prefix.json` and metadata boundary hash/count,
   capture tick/frame and separate event-prefix ID must match. The client
   selects the last eight only from that saved prefix; same-tick post-capture
   ACKs and reconstruction from `finalfeedback[-8]` are rejected.
2. Call the Dinner client with the static complete catalog: three
   `SUPPLY_INGREDIENT` strings, seven `PLACE_SETTING` strings, bare `SERVE_POT`
   and `WAIT`. **Never call `workflow.robot_tasks()` to build or filter model
   candidates**, select the model action, or provide an oracle fallback. Keep
   human policy IDs, future priorities, private timers, processed sets, claims,
   readiness flags and final evaluator state outside the request.
3. Dispatch the chosen line through explicit runtime guards, then existing
   `workflow.start_transport('robot', id, destination)` and native macros.
   `SUPPLY_INGREDIENT` must require its current acknowledged/native source to
   be the fridge; the pure workflow currently allows robot transport to
   `input_counter` from other nonconsumed locations, so it is not a sufficient
   source guard by itself. Do not re-supply human-held/processed ingredients.
   `PLACE_SETTING` requires the current cupboard source, no other actor's
   claim/hold and no completed dining placement. `SERVE_POT` requires the same
   cooked pot still supported at the stove and free for the robot. These guards
   may reject an attempted action; they must not remove it from the next menu.
4. Bridge one own ACK per completed macro after its terminal native
   same-ID release/support/closure checks and successful workflow ACK. Record
   precondition rejection or invalid output without output repair; do not
   acknowledge success merely because a request was issued or a timer elapsed.
   An accepted macro that later fails is `EXECUTION_FAILED` with `success:false`,
   not a precondition rejection; continuation after that failure is a separately
   declared native-runner decision.
   Preserve exact event-prefix cutoffs and native tick intervals. Do not append
   future human requests or human-only work/progress events to robot feedback.
5. `WAIT` advances one native second with the human and environment active,
   then observes again. Freeze the public 64-decision/500-native-second limits;
   inference wall time is separate. Explicitly declare/log handling and any
   native-time cost for invalid/rejected choices before evaluation instead of
   silently inheriting a zero-time loop or a hidden cooldown from another task.
   Report decision/time limits as incomplete, not successful completion time.

## Gates before a first model request

First apply and review the root-owned fixed-public bird/cooking-cue changes in
a new native reference with an unused seed. Preserve earlier failed views.
Check actual same-pot cooking/served visual differences, complete dining-surface
framing, head/hands/food coverage and label associations in all three saved
views. Current cues remain a failed/unvalidated input condition until that
evidence passes; do not add readiness text as a substitute.

Then freeze the new dispatcher/recorder hook, exporter/client/protocol bytes,
native/helper versions, geometry/assets, human variation, seed, camera/cue
definitions, action guards, timing/budgets, exact input hashes and model/runtime
provenance. Use the existing Pro6000 GPU0 UUID/shared-group lock and verified
frozen Qwen27B environment; own one server, preserve unrelated jobs, verify
PID/start-tick/argv, and close only owned server/environment in `finally`.
Retain full uncut video, same-tick raw inputs, outputs, ACKs, failures and final
native checks. This plan makes no model-performance, reward-learning or human
generalization claim, and starts no installation, server or native process.
