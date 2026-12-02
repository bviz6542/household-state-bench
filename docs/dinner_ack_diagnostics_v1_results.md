# Dinner: two small feedback-context diagnostics still return WAIT

Four saved-frame action questions completed without format or inference errors.
All four raw replies were `WAIT`. No reply was dispatched in Habitat, so these
are output-pattern diagnostics, not additional task trials or successful actions.

| Condition | Inputs changed from completed native-v3 decisions 51 and 63 | Prompt tokens | Raw replies |
| --- | --- | --- | --- |
| Full own-ACK history | Replace only the last-eight ACK JSON list with the full pre-capture own-ACK prefix (51 or 63 entries) | 5357 / 5993; original 3061 | WAIT / WAIT |
| ACK semantics | Keep the original eight ACKs; insert one constant factual sentence before the ACK header | 3085 / 3085; original 3061 | WAIT / WAIT |

The sentence is: "A successful WAIT acknowledgement confirms that time elapsed;
it does not by itself certify progress or completion of the joint task."
It adds no current task state, recommended action, human future or progress GT.
Both conditions preserve the original three PNGs, goal, static action catalog,
192-token action budget and generation settings. The full-history condition
changes context length and attention as well as memory availability.

These late selected cases did not respond to either intervention. They do not
prove that memory or feedback wording is irrelevant at other points, nor that
the original behavior has a unique planning cause. In particular, the semantics
sentence is an input clarification; there was no RL reward or training.

The full-history run is `outputs/dinner_full_own_ack_probe_v2`. An earlier v1
launcher stopped before any model call because its base-config file binding
referred to a differently serialized copy. Its original failure is preserved
and is not a task failure. The corrected run used the already-saved native-v3
controller config. The ACK-semantics run is
`outputs/dinner_ack_semantics_probe_v1`. Both completed two requests exactly,
closed their owned servers and released the shared physical-GPU0 kernel lock.

See [full-history originals](evidence/dinner_human_variants_pilot_v1/full_own_ack)
and [ACK-semantics originals](evidence/dinner_ack_semantics_probe_v1/actual).
Neither run claims native action acceptance, helpfulness or task success. No
output repair, retry, native seed or optimizer step was used. Together with the
eight earlier surface questions, Dinner has twelve separate diagnostic queries.
