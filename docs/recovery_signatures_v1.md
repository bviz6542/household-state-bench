# The shared failure point is recovery after a rejected action

The recorded ACK traces show different behavior after rejection, with no later
successful robot macro in these three examples. This is a descriptive finding;
it does not identify one internal cause or declare every WAIT inappropriate.

| Recorded run | First rejection, zero-based decision | Following behavior | Later native robot macro success |
| --- | --- | --- | --- |
| Family image baseline01 | 8: raisin supply, input table full | WAIT once, same rejected supply, then 53 consecutive WAIT | None before cutoff |
| Dinner generative01 v3 | 9: duplicate tomato_a, object/robot gripper owned | 54 consecutive WAIT | None before cutoff |
| Dinner learned-head03 | 4: spoon1 no longer at source | 59 requests for already-delivered plate2, all rejected | None before cutoff |
| Dinner learned-head01 control | No rejection | Eight successful macros and joint task completion | Not a recovery case |

Family's first attempted supply of a future suitcase item was useful earlier
in the episode. The issue is the persistent blocked queue after rejection,
without returning an item or delivering finished bags. In the separate rules01
case the final input slots were empty and a backpack was released, so queue
capacity cannot explain all sustained waiting. Private opportunity sets are
nonexhaustive and are not unique action GT.

Dinner head03 completes three supplies and plate2 delivery, then requests a
spoon the human has handled. Its failure ACK is already present before the
next choice, but the actor returns to plate2 and repeats that rejected action.
The trace has sixty rejected choices in succession. Those short invalid
choices advance only0.1 native seconds each, so its27.8-second failed cutoff
is not faster completion than the successful79.8-second control.

The [chart data](evidence/recovery_signatures_v1/analysis.json) comes directly
from the original ACK files. Green means a native macro completed; gray means
only that a WAIT interval elapsed; orange means rejection. Choice index is
not elapsed time. `scripts/plot_recovery_signatures.py` creates standalone PNG
and SVG figures without running a model or simulator.

## One narrow learning experiment

The [prospective recovery experiment](../configs/dinner_recovery_sft_v1.plan.json)
keeps the original sixteen positive labels, per-policy action counts and
hundred optimizer updates. It replaces the clean teacher trajectories with
new policy01/02 trajectories containing one actual duplicate-supply rejection.
That failed choice is excluded from positive labels, while its ACK remains
visible in subsequent successful teacher examples. Policy03 remains excluded
from training. No reward, mask, task rule or model input instruction changes.

This tests whether limited rejection-context exposure transfers to another
object and phase. It does not resolve the absent WAIT training examples or
promise improved task success. Native trajectory pixels and clock instants
can change after the injected action. Actual collection, learning and live
evaluation must be reported separately from this plan.
