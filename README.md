# Household State Bench

**Latest family-flow revision (2026-12-02):** R9 adds next-bag staging, a mild
packing-hand curl and held-item face/bend/place/retract. Its native validation
is pending; the completed R8 reference below is historical for these changes.

**Family goal:** the user's current goal is now
[living-room packing v3](docs/family_livingroom_v3.md): collect scattered bags
and items at the actual living-room coffee table; either partner can transport,
but only the seated person packs. The current visual revision uses a nominal 5-second held-item
interval: 4.2 seconds visibly above the bag and 0.8 seconds lowering, with the
head aimed toward the bag and the other hand at its rim. One full R8 scripted reference now validates this profile in the primary case:
12packings/4finished bags at the entrance,318native seconds and3181uncut frames
([current evidence](benchmark/evidence/family_livingroom_v3/reference08/completion_link_v1.json)). Finished bags remain on that same table until either partner carries
them to the entrance. One full historical R6 (30-second) scripted reference was validated for the primary private policy
([scoped evidence](benchmark/evidence/family_livingroom_v3/reference06/completion_link_v1.json)).
The new v3 Qwen evaluation and the other two policy variations are not yet run.
The v2 reference and model results below remain separate historical evidence. The version-specific
legacy `family_tasks`/`hsb inspect 9501` APIs still describe v2; use the new v3
definition and dedicated guarded launcher for this revised task.

**Current objective:** benchmark unmodified pretrained VLMs, diagnose their
collaboration failures, and improve observation/memory/planning at inference
time without SFT/RL or weight training. See [research scope](docs/research_scope.md)
and the [original-Qwen27B presentation summary](docs/class_presentation_summary.ko.md).
Earlier learned-head experiments remain historical exploratory records.

A visual human–robot collaboration benchmark under development. Task goals,
resources and human-policy variations are being aligned for Qwen evaluation.
The current family-trip definition is a four-bag packing workflow with human
packing at the living-room table and robot assistance. The other four tasks
retain their earlier definitions pending the same review.

**Status: `0.1.0.dev0` · research preview.** The refined task definitions and
CPU validation tools are implemented. The family primary-policy scripted native
reference has passed independent audit and actual video decode; other tasks,
policy/position variants and the general model release remain under validation.
There is no new benchmark score or leaderboard in this repository.

The first actual Pro6000 scene/asset survey has completed: one environment,
twelve sequential template inspections, 19 furniture bindings and 37
receptacles, with raw evidence and external exit proof preserved. Initial
placement is a separate [bounded prerequisite](docs/native_initial_placement.md);
this survey is not a task/reference rollout or model result.

[한국어 안내](README.ko.md) · [Tasks](docs/tasks.md) ·
[Protocol](docs/protocol.md) · [Assets](docs/assets.md) ·
[Native runtime](docs/runtime.md) · [Readiness](docs/readiness.md)

**Current family-trip specification:** [goals and checklist](docs/family_travel_packing.md),
[versioned definition](benchmark/scenarios/family_travel_packing_v2/definition.json),
[16 actual asset bindings](assets/family_travel_packing_v2.json), and
[three private adaptive bag priorities](benchmark/scenarios/family_travel_packing_v2/private/adaptive_human_policies.json).
The [primary scripted reference](docs/family_native_reference.md) completed all
12 packing operations and 4 deliveries in 274.6 native seconds, with a decoded
2,767-frame video and all ten independent checks passing. General model release
remains `native_ready=false`. The [image-based Qwen pilot](docs/family_qwen_pilot_v4_results.md)
completed 192 calls and 0/3 tasks; a separate [privileged current-state diagnostic](docs/family_native_state_diagnostic_v2_results.md)
also completed 192 calls and 0/3 tasks. No training occurred. A new
[public-mechanics control](docs/family_public_rules_v1_results.md) also completed
192 calls and 0/3 tasks. The [joint rules/current-state control](docs/family_joint_information_v1_results.md)
completed another 192 calls and 0/3 tasks; its first episode delivered two bags,
which is partial progress, not task success. The four conditions total 768
evaluation calls and twelve decision-limit failures, with zero training;
they are small diagnostic pilots, not general benchmark estimates.
Six additional [selected-frame state queries](docs/family_observation_probe_v1_results.md)
returned responses, all rejected by the strict JSON format rule. Their raw bag
location claims and partial assistant visual references are reported separately;
they add no task trials or training steps.
The experimental [Qwen adapter](docs/family_qwen_evaluation.md) and
[three-pilot controller](docs/family_qwen_pilot.md) are source-available; actual
the model download/runtime gates have passed and actual GPU inference is established. The earlier two-bin case and
eight fixed human-order examples are explicitly historical.
New tasks use the shared [authoring rules](docs/task_authoring_rules.md) and
[checklist template](docs/templates/task_checklist.json).

The reference-scene resources also include [two static context props](assets/family_reference_context_v1.json):
a finished-bag support table and a candidate packing chair. They are separate
from the sixteen movable task items. The [video rules](docs/visualization_rules.md)
define one actual overhead view plus current Spot/human tracking views, with
scripted-reference progress kept separate from model inputs. The supplied
historical videos were inspected as [layout references](benchmark/visualization/reference_inspection.json);
they are not new four-bag results or redistributed video payloads.

Native-authoring work now includes [actual asset geometry evidence](docs/native_asset_feasibility.md)
and a [guarded first-survey workflow](docs/native_authoring.md). These remain
separate from task-level native validation.

## Quick start — CPU only

Python 3.10+; this layer needs neither a GPU nor Habitat/PyTorch.

```sh
python -m pip install -e .
hsb validate
hsb inspect 9501
hsb inspect 9501 --legacy
hsb build --legacy --out outputs/historical-final-state
hsb native validate --plan benchmark/native_authoring/authoring_plan_after_reference_context.json
python -m unittest discover -s tests -v
```

`build --legacy` produces historical task blueprints and their public projections. It does
not generate native episodes, assign experimental seeds, initialize a simulator,
or claim physical success. The native run command rejects unvalidated blueprints.
See [runtime instructions](docs/runtime.md) for the preserved original worker,
human scheduler, Qwen interface, external data, and native environment requirements.

## Five scenarios

| Case | Theme | Refined assets and final arrangement |
| --- | --- | --- |
| 9501 | Family trip / 가족 여행 준비 | Human packs 12 items seated into four bags; completed bags delivered to the entrance. One scripted reference validated; two distinct three-episode Qwen conditions remain unsuccessful. |
| 9502 | Dinner table / 저녁상 준비 | A casserole, two plates, two spoons and bread; serving and cleanup items sorted into bins. |
| 9503 | Guest stay / 손님맞이 | Preserve the original guest-stay final-state objective and assets. |
| 9504 | Drawing / 그림 활동 준비 | Preserve the original drawing objective, including the actual activity book. |
| 9505 | Workspace relocation / 재택 작업 공간 이전 | Actual laptop, monitor, keyboard, mouse and dock; spare electronics and play materials sorted into bins. |

9501 now uses `family_travel_packing_v2`; 9502–9505 retain their earlier definitions
pending goal/resource review. Reusing case IDs does not inherit old native
instance handles, poses, seeds, or results.

The new [dinner v5 motion reference](docs/dinner_v5_motion_reference.md) raises
the knife hand by 8 cm, adds carrot/onion to five ingredients and requires
25 seconds of native grasped-ladle stirring. One primary-policy scripted run
completed in 119 native seconds with a complete 1,221-frame video. V5 model
evaluation remains zero; the original Qwen evaluation below retains v4 conditions.

The separate [dinner v4 workflow](docs/dinner_preparation.md) now has a complete
primary-policy scripted reference: three ingredients washed, chopped and added,
the same pot delivered and eight dining objects supported, 79.8 native seconds,
829 decoded frames and ten independent checks. The [raw cooking-cue review](docs/dinner_raw_cue_run05_observation.md)
found insufficient visibility; a [setup-only fixed-camera search](docs/dinner_camera_selection_run06.md)
passed no candidates. An [additional fixed stove source](docs/dinner_stove_closeup_run07_08.md)
shows the change in operator QA. The subsequent [v2 composite](docs/dinner_qwen_v2_pilot.md)
uses three model images from four native sources. Its [first actual Qwen episode](docs/dinner_qwen_pilot_v1_results.md)
made 64 calls and completed 0/1 tasks: three ingredients delivered, one rejected
repeat supply and 60 WAIT choices. The full 763-frame recording and eight
provenance/video checks passed. Dinner training remains zero and general release
is still `native_ready=false`. A separate [four-frame surface probe](docs/dinner_surface_probe_v1_results.md)
returned SMOOTH_SURFACE on all four images, including two coloured-piece
references, so the task failure is not established as a pure planning deficit.
With a [predeclared fixed-center crop](docs/dinner_surface_crop_probe_v1_results.md),
the same four questions instead returned PIECES/SMOOTH/PIECES/SMOOTH, matching
the nonblind assistant references. A subsequent [native v3 episode](docs/dinner_native_crop_v3_pilot_v1_results.md)
still completed 0/1 tasks, with the same 64 action texts and 60 WAITs. Its full
763-frame video and actual first/final input audit passed. The two Dinner
episodes total 128 task decisions; physical questions and zero training remain separate.

## Preserved final-state contract (`--legacy`)

The rules below describe the pinned historical snapshot, not the corrected
four-bag family workflow. Its compiler/data are retained for reproducibility.

- **12 movable physical objects:** ten ordinary objects and two real open bins.
- **15 current predicates:** twelve on/inside relations, two exact-content
  checks, and one joint empty-hands condition. Predicates can become false again.
- **Shared actions:** `MOVE object_id furniture_id`, `PACK object_id bin_id`,
  `WAIT`, `FINISH`. Every ordinary object remains a PACK candidate for either bin;
  physical fit can fail. A closed bag prop is not a PACK target.
- **Actor-free goals:** no required robot/human assignment or mandatory order
  between independent actions. The human has four private priority actions.
- **Robot observations:** current factual captions and 1–3 temporal mosaics,
  each with birdview and external robot/human views. No future human plan,
  private evaluator state, or action recommendation enters model inputs.
- **Budgets:** 48 robot choices and 12,000 native ticks; simulation pauses during
  inference. `FINISH` is immediate, without a human grace period.

Timed cooking, washing, installation, typing, hidden-item packing, forced robot
roles, buffer-capacity changes, and RL rewards from older prototypes are outside
this version. See [protocol](docs/protocol.md) for the exact boundary.

## Repository map

```text
src/household_state_bench/  portable compiler, CLI and packaged definitions
benchmark/definitions/    editable task designs and pinned source definitions
benchmark/scenarios/      current versioned goals, checklists and private human declarations
assets/                   selected model payloads, catalog, hashes and rights
vendor/household_state/   byte-preserved source runtime and provenance
scripts/                  source-only runtime integrity and dependency checks
tests/                    CPU schema, public/private and portability checks
docs/                     protocol, assets, native setup and readiness
```

The selected replacement models and their source records are included under
`assets/payloads/`. Large scene assets, unchanged upstream assets, model weights,
virtual environments, generated episodes and historical run outputs remain
external to Git. Their manifests and source requirements are documented.

## Reproducibility and reporting

The source protocol is pinned to the supplied 2026-11-29 handoff archive
(`f8f9877ace6e6796931c8d6666ee1b0e5b95d473d01b567a9cd839f3e01886a8`).
Native evidence from earlier prototypes is not a score for these refined tasks.
The original reference policy can access private information and must be labeled
as privileged; it is not an equally informed model baseline.

Before reporting new results, complete the [native readiness gates](docs/readiness.md),
freeze episode/source/asset/model hashes and fresh seeds, retain initial-state
and camera pairing evidence, and preserve failed and interrupted attempts.

## Rights

See [LICENSE.md](LICENSE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Asset-specific rights remain attached to their original sources. No blanket
open-source license is asserted for imported code with unspecified terms.
