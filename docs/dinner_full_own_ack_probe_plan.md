# Full own-ACK history: small prospective action-pattern probe

This draft changes only the history window for **two saved late inputs** from
the completed native V3 episode: decisions 0051 and 0063. It adds no task trial,
native rollout, seed claim or training. It implements no runner and sends no
model request. The [draft plan](../configs/dinner_full_own_ack_probe_v1.plan.json)
is explicitly PROBE_ONLY, not native V4.

Source binding is **PENDING**. Local metadata and prefix files were present
during preparation, but the original request and selected image files were not
complete. Therefore all case image/request/prefix hashes and counts remain
unbound (`null`); neither partial files nor previously reported results stand
in for their verification. Missing sources must not be replaced with another
frame. A separately frozen successor manifest is required before any query.

## Exact single change

Keep the original three PNGs, V3 public goal/instructions, complete twelve-action
menu, checkpoint, greedy non-thinking settings and 192-token output budget.
Reuse the already recorded last-eight condition as the baseline; do not query
it again. The new counterfactual replaces only the original ACK JSON list with
**all rows of that same saved pre-query own-ACK prefix**. Do not add a “remember”
instruction, condition label, summary, selected human state, readiness, advice
or action recommendation. Every actual ACK field/value and order stays intact.

The current action client constructs its text as:

```text
exact original prompt.txt

YOUR ACTUAL PAST ACTIONS AND ACKNOWLEDGEMENTS
json.dumps(frozen_prefix[-8:], ensure_ascii=False)

Choose exactly one action line from the same complete static list:
the original twelve exact strings
```

The counterfactual uses `frozen_prefix[:]` at the one JSON-list position. Locate
that list with the known header and `JSONDecoder.raw_decode`, verify its exact
last-eight rendering and untouched footer, and replace only the list span.
Clone the original request's three image entries and all other payload fields.
Do not rebuild the public prompt from a later protocol file, use global string
replacement, or send the indented archive as a differently formatted block.

## What history exists and where its boundary comes from

`DinnerNativeModelLoop.choose` copies `dispatcher.feedback` **before capture**.
The exported `own_ack_prefix.json` stores that full completed robot prefix with
canonical JSON bytes. The client validates its hash/count and capture boundary
against `metadata.own_ack_boundary`, then `own_feedback_prompt` selects only the
last eight rows for the original wire text. Thus the proposed condition changes
what is shown, not which actions actually happened.

Each row has exactly `action`, `outcome`, `success`, `tick_start`, `tick_end` and
`detail`. Outcomes distinguish success, completed WAIT, precondition rejection,
invalid output and accepted-but-failed execution. Preserve these actual values;
do not convert human work or private progress into robot ACKs. Validate every
row and canonical prefix bytes before use.

The prefix's own row count differs from `metadata.ack_id`, which is the global
event-prefix boundary and can include human events. All ACKs must finish by the
image tick, but that check alone cannot exclude a later same-tick rejection.
The saved full prefix/hash/capture boundary is authoritative. If checking the
event log, use only `events[:ack_id]`, excluding the event at `ack_id` itself.
Never recover history from final feedback or append later events. Saved
`frame_id` is the next encoded slot, not a source-to-video alignment certificate.

## What an answer would mean

The output remains exactly one of the original twelve action strings. Report
WAIT versus supply/setting/pot action patterns, invalid formatting, and
infrastructure errors separately. This probe executes **no returned action**,
so native acceptance, precondition satisfaction, usefulness, optimality and task
success are all **not evaluated**. A non-WAIT response is not an improvement
claim. No action GT or preferred recovery is supplied.

Before querying, freeze complete original source hashes, baseline text
reconstruction and two new requests. Record original/new token counts and
three-image processor groups. If full history exceeds an endpoint/context
limit, exclude it; do not silently truncate or summarize. Exactly two new
full-prefix requests are proposed, without retries or answer repair.

These two frames come from one selected failed trajectory. A different output
would not establish successful collaboration; unchanged output would not prove
that memory is irrelevant. History length changes both access to earlier own
action evidence and prompt length/attention allocation. This is a small
prospective inspection of the known eight-ACK window, not a general memory
benchmark, a new task result, or RL.
