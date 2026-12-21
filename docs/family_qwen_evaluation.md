# Family Qwen evaluation

The actual evaluation adapter is separate from the scripted reference. It uses
the same native world, human controller, transport skills and task state machine.
Only robot choices come from the frozen model. Source code and CPU tests are not
evidence that a model has been loaded or a trial has run.

The [primary native reference](family_native_reference.md) is independently
validated. The [first actual three-policy Qwen pilot](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/family_qwen_pilot_v4_results.md)
has completed: 192 model calls, three decision-limit task failures, zero training.
Use the [bounded three-pilot controller](family_qwen_pilot.md) for separately
declared new runs; it manages one owned server and GPU0 lock.

## Frozen first-pilot setting

- Model: `Qwen/Qwen3.8-27B`, revision
  `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`; its downloaded architecture is
  `qwen3_5`. No LoRA, optimizer, training or action-ranking head is used.
- Execution: Pro6000 physical GPU0 only, with its pinned UUID. The native worker
  and one owned local model server share that GPU; no other process is stopped.
- Inputs use **public protocol v2**, exactly three current images in bird, human,
  robot order. Default `identity_captioned` uses current object/actor ID captions
  and the three fixed public region IDs `pack_station`, `ready_station`,
  `entrance` on bird only. Those roles ground task-defined table locations;
  they do not label an individual bag as ready. The static mission,
  full 29-action grammar and last eight own execution ACKs are included. Selected
  human policy, future order, semantic packed counts and privileged progress are
  excluded. `current_caption` is a separately declared diagnostic condition.

- Each choice starts one long native transport skill or a one-second WAIT. Human
  work continues during transports and waits. Native simulation is **paused
  during inference**, so measured HTTP wall latency and native task time are
  reported separately. This pilot does not measure inference-latency-aware HRI.
- Initial bounds: 64 model decisions and 500 native seconds, greedy non-thinking
  decoding, maximum 192 generated tokens, up to 1,048,576 pixels per image. No
  prompt truncation, output repair, resampling or oracle rescue is performed.
- Human policies are authored examples, not a validated held-out human dataset.

The original `inference_protocol.json` (v1), native reference, saved v1 samples
and video remain unchanged. V2 is a separate source/packaged
`inference_protocol_v2.json`. It adds only public static region semantics and
location captions; all sixteen object IDs and twenty-nine actions are unchanged.
Both captioned conditions require the three actual projected public anchors.
The `raw_vision` ablation retains the three raw images without overlays.

The strict text dispatcher accepts only `SUPPLY_ITEM <item>`, `RETURN_ITEM
<item>`, `DELIVER_READY_BAG <bag>` and `WAIT`. Every static option stays offered.
Wrong-state commands receive actual failed-precondition ACKs. A supply may be
for a different bag than the current human work; the dispatcher does not mask
that strategic choice using private intent. Invalid text is retained unchanged
and advances a one-second interval before the next decision. Native/API/model
infrastructure failures stop and remain separate from model task failures.

## Launch after the reference video is accepted

Coordinate GPU0 ownership first. Finish the existing model downloader and use its
verified runtime; do not duplicate either installation or download. A model root
must contain the complete checkpoint, `config.json` and
`download_provenance.json` with the exact `repo_id` and `revision` above.
The model server is an explicit launcher; importing its source never loads it.

```sh
# Run on Pro6000 only, using the verified Transformers environment.
CUDA_VISIBLE_DEVICES=0 MODEL_PYTHON scripts/serve_family_qwen.py \
  --repo REPO --model-root PINNED_MODEL_ROOT --port OWNED_LOOPBACK_PORT \
  --startup-record NEW_EXISTING_PARENT/startup.json

# Run with the existing Habitat Python. The reference audit must be PASS and
# must have actually decoded the complete reference video (--decode-video).
CUDA_VISIBLE_DEVICES=0 HABITAT_PYTHON scripts/run_family_qwen.py \
  --repo REPO --runtime VERIFIED_RUNTIME_PATHS_JSON --out NEW_RUN_DIRECTORY \
  --seed FRESH_UNUSED_SEED --model-root PINNED_MODEL_ROOT --port OWNED_LOOPBACK_PORT \
  --reference-audit SUCCESSFUL_DECODED_REFERENCE_AUDIT \
  --condition identity_captioned --max-decisions 64 --max-seconds 500
```

`serve_family_qwen.py` uses Transformers/SDPA directly and implements only the
local `/v1/models`, `/health` and `/v1/chat/completions` routes needed here. It
accepts only the three supplied local PNGs, validates actual processor image
grids, keeps all parameters frozen on `cuda:0`, and never downloads or offloads.
The HTTP client also supports the preserved compatible local server protocol.

## Evidence and interpretation

Each `decisions/NNNN/` directory contains three raw PNGs, the selected model bird
image, public prompt and sample metadata, the exact inference request, raw server
response and unmodified decision. The exporter metadata describes its pre-request
sample creation; the separate inference transaction records that a request was
actually sent. Record model/server provenance and tokenized image counts.

`robot_feedback.json`, `events.json`, `private_actual_sequence.json`, source
snapshots, `result.json`, full `qwen_evaluation.mp4` and owned cleanup evidence
retain actual outcomes. `TASK_TIMEOUT` and `DECISION_LIMIT` are completed
unsuccessful evaluations; `INFRASTRUCTURE_ERROR` is not a policy failure.

`private_analysis/decision_contexts.json` is never a model input. It records
current active-bag help and released completed bags only for later analysis.
WAIT while the human is blocked and immediate help exists is counted separately.
Supplying outside the current active bag is descriptive, not automatically an
error: it can be reasonable preparation. This immediate-help set is not exhaustive
complementary GT and does not declare one unique correct action. Use actual
blocked queues, repeated rejections, human waits and final success to distinguish
useful preparation, ordering errors and ineffective waiting.
