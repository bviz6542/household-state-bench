# Household-State-Bench · December 2026 pilot

How does a robot update its assistance when the human has already moved on?
Five activities share a home and a Spot robot. The human responds to the task
state. The robot sees three synchronized views, the task and its own recent
feedback. The person's future action sequence stays private.

[Episode results](episodes.csv) · [Reviewed transitions](transitions.csv) ·
[Dinner comparison](dinner_comparison.csv) · [Packing replay controls](packing_replays.csv)

## What happened

All 15 selected episodes reached their goals, including two corrected packing
replays. In three episodes the person did all the transport. Across the 15
retrospectively selected transitions the robot responded appropriately in six,
missed all available opportunities in seven and had no decisions left in two.

| Activity | Scripted reference | Example from the model runs |
| --- | --- | --- |
| Dinner | [Video](https://youtu.be/uNRddMeNTwM) | All three supplied ingredients. Only Astra served the first bowl. Qwen missed 86 opportunities before the person took over. |
| Family travel | [Video](https://youtu.be/IEX_gmde4fc) | Two runs originally timed out. Keeping all 64 choices per run fixed, the human finished the remaining bags after the controller fix. |
| Home exercise | [Video](https://youtu.be/OG2YzC-UUvA) | Kimi delivered the kettlebell eight times and returned it seven times before use. |
| Workspace | [Video](https://youtu.be/-IehxD0hzYw) | Kimi had zero requests in the three error categories and made zero transports. |
| Evening hygiene | [Video](https://youtu.be/jMx24bNLTDY) | The person moved all three items with Qwen and Kimi. Spot moved all three with Astra. |

The videos show scripted demonstrations. The table describes separate VLM runs.
One selected episode per pairing, differing execution settings, and one
reviewed transition per episode limit generalization. These observations do
not establish a controlled ranking or a causal effect of a controller.

## Recompute the reported numbers

From the repository root, use Python 3.10+ with its standard library.

```sh
python benchmark/evaluation/pilot_20261221/rescore.py
```

Optional `--out scores.csv` writes a fresh table. The script independently
counts movements, waiting, request categories and reviewed responses, reads
the recorded terminal state and time, then compares every field to the
published CSV. No GPU, model, network, or Habitat installation is required.

The [reduced records](records/) retain the events required by the scoring
predicates, the simulator's terminal fields, compressed human waiting intervals
and normalized robot commands with feedback. The original source-file
[SHA-256 digests](source_sha256.json) refer to externally stored inputs,
not the reduced JSON. Each reviewed interval and set of acceptable actions
is a retrospective annotation. The CPU check cannot establish that an image
was legible, independently recover scene semantics or rerun the simulation.
The two pre-cue budget exhaustion labels come from the review records.

## Eight measures

1. Success requires reaching the native goal before the deadline.
2. Completion time is in simulated seconds. Inference time is excluded.
3. Human transport counts confirmed placements, including repeats. Robot moves
   are also reported for comparison.
4. Human workflow waiting counts time blocked by an input, route or shared
   resource. The task-specific rules exclude planned rests and active portioning.
5. Redundant requests repeat completed or unnecessary work.
6. Premature removal covers early kitchen cleanup, unfinished bags,
   equipment before the exercise ends, and a towel before release.
7. Conflicts target claimed or held resources, including hidden claims.
8. Adaptation delay counts missed opportunities before the first acceptable
   response. Zero means an immediate response. A blank delay with
   `unobserved` reports the number of missed opportunities separately.
   `budget before cue` means the model had no choice left at the transition.

Rejected requests still count in measures 5–7, and the categories can overlap.
A rejection does not imply that the physical move occurred. The `WAIT` action
can be appropriate if the person is already carrying the last object.

## Experimental conditions

- Qwen 27B and GPT-6 Astra use archived decisions. The Astra dinner session
  switched to longer waits. Its 82 continuation rows do not add decisions.
  The hygiene episode used a different seed and the [towel release fix](../../../docs/hygiene_v3_robot_towel_release.md).
- Kimi-VL used a 48-token cap and at most one retry on the same observation
  for malformed output or an immediate repeat of a rejected request.
  The final answer remained literal. A retry counts as part of one decision.
- Two packing runs originally stalled with a bag waiting. Each replay reused
  the same decisions and verified observations through the final feedback.
  Only then could the human promote a waiting bag and approach the table more
  closely. The deadline and goals stayed fixed. Each replay added 13 human
  transports and zero robot transports. Only the replays enter the final table.
- The [operator notes](operators/README.md) describe the native changes.
  Original images, model weights, raw prompts and machine-specific run
  directories are external. Keep offline evidence separate from model inputs.
