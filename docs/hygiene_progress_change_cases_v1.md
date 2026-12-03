# Private progress-change probes for evening care

These six pairs are **CPU task-state fixtures, not captured observation pairs or
model results**. They preserve the existing eight-work routine, its three private
preference orders and the two movable help items: the towel and folded night
clothes. Toothbrush, paste, cup, cleanser, shampoo, lotion and dryer remain at
their existing homes. No delivery chores, forced waiting, timings, assets or
runtime human policies are added.

| Change boundary | Assistance that changes | Interpretation limit |
| --- | --- | --- |
| Human starts fetching the clean towel | Robot towel supply becomes a duplicate/conflicting attempt | Clothing prefetch may still help |
| Human releases the towel at the basin | Repeating towel supply becomes redundant | Several other preparations can remain useful |
| Released towel between face/hair drying versus after both | Towel return changes from premature to useful | Same released position alone cannot reveal completion |
| Human starts returning the used towel | Duplicate robot return becomes conflicting | A rejected attempt is not actual disruption |
| Human takes over the folded-clothing fetch | Robot supply becomes duplicate; waiting may be justified | Worn semantic clothing is never a folded transport object |
| Clothing is prepared while the human still uses the towel | Valid prefetch gives way to permitted waiting | Active care is not missing-input workflow starvation |

The [case bank](../benchmark/scenarios/after_work_hygiene_v2/private_progress_cases_v1.json)
uses the shared `progress_assistance_case_v1` schema. Its before/after contexts
are private evaluator annotations. The [variation profiles](../benchmark/scenarios/after_work_hygiene_v2/private_variation_profiles_v1.json)
reference the existing policies; they do not introduce a hidden new timed script
or claim native coverage of every variant.

`hygiene_v2_progress_cases.private_context` derives the alternatives from the
existing pure workflow's current support, use, claim and transport state. It
separates current help from valid prefetch, keeps unlisted actions unknown and
does not manufacture resident-tool transport. It never mutates the workflow or
hooks into model inputs. Its shared-scorer bridge is deliberately CPU-only:
even synthetic confirmed cues cannot become measured model scores.
While its own transport is running, the adapter emits unknown help annotations
and an explicit in-flight flag, rather than treating that claim as a new human
conflict or response opportunity. Unrelated native executor jobs are not inferred
from the pure workflow.
An empty non-exhaustive help list does not itself justify WAIT. Its default
remains unknown; the two conceptual permitted-WAIT cases explicitly declare
the current human activity and already prepared movable inputs as their basis.

Every authored pair currently has `observation_status=UNKNOWN`, no native
evidence and `measured_results=null`. In particular, the released-towel
face/hair boundary has insufficient public information by default. The actual
inference request contains three current images and recent **own** feedback;
it does not automatically contain the earlier human video. A future capture
must supply auditable public history or a sufficient present cue, such as the
person visibly doing later vanity work, before this ambiguity can count as a
model error. Private phase/claim knowledge cannot replace that evidence.

Future decision-level diagnosis starts at the first actual new public
observation after a change, when the robot has a decision opportunity. Its own
in-flight action is excluded; human activity does not make the robot in-flight.
A change after the last model observation remains unobserved or censored.
Whole-episode success, native completion time and human transport effort stay
separate. Neither an available prefetch nor a non-exhaustive help set makes an
individual WAIT or unlisted action automatically wrong.

The physical garment QA/rendering issue is independent of this task-design
layer. These CPU probes do not qualify a new reference, repair garments or
establish new VLM performance.
