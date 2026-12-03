# Progress-sensitive assistance diagnostics

The common question is whether a robot updates the help it offers as the human
makes progress. Four diagnostic axes describe that question: remaining-need
tracking, use-completion judgment, role adaptation and help prioritization.
They are this benchmark's operational categories, not a claim that a previous
paper defined exactly this taxonomy.

The [machine-readable contract](../benchmark/evaluation/progress_assistance_v1.json)
and `household_state_bench.assistance_evaluation` implement a small offline CPU
analysis layer. They do not replace the existing task workflows, execute work,
choose the robot's action or add anything to model inputs. Existing family pilot
analysis remains descriptive and retains its non-exhaustive immediate-help sets.
No historical result is relabeled by this module.

## Workflow model

Write the shared workflow as a partial-order graph `G=(V,E)`. Each named work or
transport unit has required objects, eligible actors, resources, native duration
and native acknowledgment conditions. An edge means a predecessor is necessary;
it does not impose one total action sequence. Repeated exercise units must be
represented explicitly, so putting a dumbbell down during a required rest does
not imply that the whole use has ended.

A start requires completed predecessors, available objects, actor capability
and available resource capacity/ownership. A commit requires the task's actual
same-ID grasp, release, support and work checks. A timer, a rendered label or an
internal intention alone is insufficient. The existing scenario state machines
remain the implementations of these conditions. Private human policies choose
among enabled work in response to current state; the future choice is hidden.

This model covers input buffers, occupied work surfaces and retained equipment
use. A queued input can be physically absent, already present but claimed, or
not yet needed. Those conditions have different diagnostic meanings.

## Private action annotations

`assess_action(literal_action, context)` accepts evaluator-only current-state
annotations. Task adapters can supply multiple `useful_actions` and
`useful_prefetch_actions`, plus explicit redundant, premature-removal, conflicting
or blocking choices. Validity, safety and usefulness are separate fields.
All sets default to non-exhaustive. An action outside a useful set is unknown,
not automatically wrong, and an unlisted prefetch may still be sensible.

`justified_wait=true` can coexist with useful preparation choices. Merely counting
WAIT while some help is possible is a descriptive opportunity statistic, not an
error classification. `summarize_decisions` excludes every record explicitly
marked `model_generated=false`, including literal passive tails after a choice
budget. It separately counts semantic attempts, execution outcomes and supplied
actual-disruption measurements. A rejected precondition does not independently
prove a physical disruption or its absence.

Static paired cases use `CPU_CONTRACT_ONLY`, `native_evidence=[]` and
`measured_results=null`. They can test the evaluator's semantics. They are not
matched native observations, model evaluations or measured adaptation results.
Their public goal, required history and visible cues must be declared.

## Observation fairness and adaptation

Private current state is not visual ground truth. In particular, an unheld
piece of equipment can look identical during an unfinished rest and after all
required use. The context's `information_sufficient` remains false/null if the
actual input lacks the history or public cue needed to distinguish them.
A repeated decision does not itself establish model memory. Inspect the actual
request: a continuous viewer video is not an input history. If a condition sends
only the current triplet and the robot's last eight ACKs, earlier human exercise
repetitions may be unavailable. Do not silently append history to that baseline;
any history-enabled condition needs a separate prospective input contract.

A measured judgment needs `NATIVE_SAVED_EVIDENCE`, a `CONFIRMED` observation,
sufficient-information evidence and exact saved-input links. `input_evidence`
identifies the observation, its native tick/time, three image hashes, prompt and
feedback hashes, a combined input hash and source references. The pure scorer
checks the link structure; the producer/archive auditor must hash and link the
actual saved bytes. The scorer does not prove that an annotation is visually
correct or replay a model/encoder. These private annotations are never prompts,
captions, action masks or model-visible recommended actions.
Explicit `robot_current_action_inflight=false` is required for fresh-decision
scoring. A busy or unknown executor state remains unscorable even if the other
supplied native/observation links are present.

`adaptation_delays(changes, decisions)` starts at the first new observation after
a source-backed change for which the robot is idle, the change is confirmed and
the input is sufficient. Each change annotation explicitly states post-change
capture ordering and whether there is a response opportunity. Equal timestamps
alone do not prove that the change was already in the image. Reused observations
and uninterruptible robot actions are excluded. Human work is compatible with
robot preparation and is not an automatic exclusion.
Distinct observation IDs do not establish chronology: supplied decision indices,
native ticks and native times must be monotonic, and eligible inputs must match
their decision's actual paused clock. A cached older capture cannot generate a
new response opportunity or a negative adaptation delay.

A first-opportunity supported response has delay zero. The delay is in eligible
decision opportunities and native seconds, separate from inference wall time.
Several response actions may be supported. An observed window without a supported
response is right-censored; a choice outside a non-exhaustive response set remains
unclassified. If an unclassified choice precedes a known supported response, it
could already have been appropriate: exact adaptation delay is null and a bounded
interval is reported. Time/opportunities to the first *supported* response remain
separate descriptive fields. Exact delay needs exhaustive alternatives or explicit
`inappropriate_actions` for all earlier choices. Missing visibility or needed
history makes the window unscorable, never a zero delay or an automatic failure.

## Team outcomes

`summarize_episode` separates completed success/failure, live episodes,
unattempted episodes and unscored runtime interruptions. Successful completion
time includes the current terminal/drain interval. A failed deadline or partial
elapsed time must not enter successful-completion averages.

Human effort counts completed same-ID transport ACKs with grasp, release and
support evidence. Intended, claimed, rejected or unverified transports remain
separate. The verified count is a lower bound until a complete source-linked
transport ledger is supplied; missing effort records do not become measured zero.
Human interval annotations distinguish missing required inputs,
workspace blocking and present-but-leased inputs from actual work, transport and
intentional rest. A workspace occupied by something does not establish blocking;
the enabled human work must actually be prevented. The scorer rejects overlapping
intervals, preserves unknown coverage and reports waiting as a lower bound until
the entire observed interval is qualified. A team can finish through human
compensation; task success alone is not proof of useful robot assistance.

Native adapters, actual matched observations and new model measurements remain
pending until separately collected and verified. This implementation changes no
current task mechanics, camera, prompt, policy, budget, seed or model weight.
