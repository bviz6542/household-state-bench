# Progress-sensitive assistance across five task families

These changes implement the recent paper discussion as private CPU contracts.
They do not turn conceptual states into measured native observations or alter
the original Qwen 27B inputs. No training is part of this work.

| Family | Change in what help remains useful | Declared pairs |
| --- | --- | ---: |
| Family travel | Selected bag, arrived items, occupied slots, finished bag, human takeover | 7 |
| Dinner | Human ingredient supply, actual prep/portioning, last tool use, shared delivery | 5 |
| Evening hygiene | Towel supplied or still in use, laundry, clothing fetch, legitimate prefetch | 6 |
| Workspace relocation | Save completes, keyboard area clears, human claims or delivers a device | 4 |
| Exercise | Temporary dumbbell release versus whole exercise completion, recovery needs, human fetch | 4 |

The four diagnostic axes are remaining-need tracking, use-completion judgment,
role adaptation and help prioritization. They are this project's working
categories, not a claim of a standard taxonomy or research novelty.

The index `benchmark/evaluation/progress_case_index_v1.json` locates all 26
conceptual pairs. Before/after labels need not represent an actual replay:
for example, different first-bag selections are counterfactual semantic states.
All 52 authored states retain UNKNOWN observability and no measured results.
Existing native runs remain historical evidence for their own frozen versions.

## What the code now supports

The common `assistance_evaluation` module separates useful current help, useful
prefetch, redundant help, premature removal, role conflict, workflow blocking
and justified waiting. Useful sets are partial: an unlisted action stays
unknown. A list of useful alternatives does not by itself prove that WAIT is
wrong. A possible later slot delay is not a measured obstruction.

Scenario adapters read current workflow state into private annotations. They
do not dispatch native actions or feed private state to a model. An active
robot transport is not a fresh decision opportunity. Optional human preference
profiles retain both actors' existing transport capabilities.

Evaluation needs a fresh, actual public input after a visible change, enough
public evidence and an explicit idle decision opportunity. Same-tick camera
images and the robot's last eight feedback records do not automatically reveal
how many repetitions a human has completed or everything previously packed.
Without sufficient observable evidence, a semantic native-state answer is not
a fair visual error label.

## Native work still required

Capture the declared situations using frozen scenario versions and actual
human actions; preserve same-tick bird/human/robot input, public mission,
literal model output, own feedback, native ACKs and current terminal state.
Review whether the current public input identifies the needed distinction.
Only then link a case to measured model decisions. Do not synthesize images,
label private future plans as visible or force one complementary action.

Report final success separately from robot contribution, attempted interference
separately from actual disruption, model WAIT separately from passive tail, and
human work/rest separately from workflow waiting. Failure elapsed time is not
successful completion time. Incomplete ledgers yield unknown totals or explicit
lower bounds, rather than zero.

Run the read-only CPU inventory check after integration:

```powershell
$env:PYTHONPATH='src'
python scripts/validate_progress_assistance_cases_v1.py
```

The validator checks author/package byte parity and the CPU-only scoring
boundary. It does not run Habitat, a model, image inference or a native audit.
Metadata aliases are read losslessly. Workspace/exercise combined public
information notes remain combined; the checker does not guess history or cue
labels or mark information sufficient.
