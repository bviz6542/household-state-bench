# Household State Bench

[**December 21 pilot**](benchmark/evaluation/pilot_20261221/README.md) · Five tasks, three VLMs, eight measures and CPU rescoring.

**Current objective:** benchmark unmodified pretrained VLMs, diagnose their
collaboration failures, and improve observation/memory/planning at inference
time without SFT/RL or weight training. See [research scope](docs/research_scope.md)
and the [original-Qwen27B presentation summary](docs/class_presentation_summary.ko.md).
Earlier learned-head experiments remain historical exploratory records.

A visual human–robot collaboration benchmark under development. The current
five tasks are family travel packing, dinner preparation, home exercise,
after-work personal care and workspace relocation. The listed reference versions each have a complete scripted
Habitat trace for one authored condition; later V2 drafts require separate evidence. Frozen Qwen27B executions and
their limitations are recorded separately below.

**Status: `0.1.0.dev0` · research preview.** A completed reference establishes
one feasible execution, not coverage of every action, human variation or layout.
General native readiness remains limited; preserved runtime interruptions are
distinguished from model task failures. There is no aggregate benchmark score
or leaderboard in this repository.

The first actual Pro6000 scene/asset survey has completed: one environment,
twelve sequential template inspections, 19 furniture bindings and 37
receptacles, with raw evidence and external exit proof preserved. Initial
placement is a separate [bounded prerequisite](docs/native_initial_placement.md);
this survey is not a task/reference rollout or model result.

[한국어 안내](README.ko.md) · [Tasks](docs/tasks.md) ·
[Protocol](docs/protocol.md) · [Assets](docs/assets.md) ·
[Native runtime](docs/runtime.md) · [Readiness](docs/readiness.md)

**2026-12-03 snapshot:** [Latest video gallery and exact version limits](docs/scenario_gallery_20261203_v2/README.md). Latest Family R19 has one incomplete27B episode. Latest full112 Dinner has64 actual responses but its later human placement branch interrupted, so the task score is unassigned. Workspace V5b reference is complete; matching V5 model execution is still pending. New Exercise/Personal-care V2 code and assets are published as development checkpoints, not completed full runs.

## Current five-task evidence

| Task | Complete scripted reference | Actual frozen Qwen27B evidence |
| --- | --- | --- |
| Family travel packing / 가족 여행 준비 | [Living-room v3, R19](docs/family_livingroom_v3.md): twelve items packed and four bags at the entrance; one private05 division, with Spot promoting waiting bags. | [Earlier v2 pilot](docs/family_qwen_pilot_v4_results.md): three decision-limit failures. [R19 actual27B](docs/family_livingroom_qwen_r19_actual_v1.md):64 choices,54 WAIT, one/four bags delivered; incomplete at1200native seconds, with a long separately logged passive tail. |
| Dinner preparation / 저녁상 준비 | [Revised full112 reference](docs/dinner_human_motion_v9_full_reference.md): five ingredients, two bowls, table setting and cleanup. | [Latest full112 V2 actual27B](docs/dinner_full112_qwen_actual_v2.md):64 valid outputs,35 WAIT, six positive macros,23 rejections; later human bowl-placement runtime interruption is unscored. The earlier zero-query input error is preserved. |
| Home exercise / 운동 | [R28](docs/exercise_reference_r28.md): original barbell three-repetition motion, block stretching, towel use and actual tool cleanup. | [V9 static-grammar pilot](docs/exercise_static_grammar_v9.md):48 valid outputs,35 WAIT, two positive supplies, no returns; current task incomplete. New session V2 is development, not this result. |
| After-work personal care / 씻기 | [H22](docs/personal_hygiene_completion.md): brushing, face washing, drying, moisturizing and six-tool final cleanup. | [V24 pilot](docs/personal_hygiene_access_v24.md): the current task goal was reached after the final model choice; the adaptive human finished cleanup. The model repeatedly supplied tools and chose no returns. |
| Workspace relocation / 재택 작업 공간 이전 | [V5b natural-carry reference](docs/workspace_natural_carry_v5.md): low carry posture, distinct Save/Dock actions and seated-work completion. | [Earlier R15 pilot](docs/workspace_reference_v15.md): incomplete at the remaining-time admission rule. This is not a V5 result; V5 model execution is pending. |

These are scoped development examples, not matched-version/seed speed trials.
References are feasible scripted demonstrations, not unique optimal GT. Hygiene's
terminal success does not establish correct model stopping or cleanup decisions;
workspace's conservative admission boundary is not proof of a pure VLM planning
failure. Follow each task report for original videos, current-state evidence,
runtime limits and preserved unsuccessful attempts. No training was used in
these current evaluations.

## Historical family v2 and observation diagnostics

The earlier family-trip specification remains preserved: [goals and checklist](docs/family_travel_packing.md),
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

## Preserved original five-case catalog

The following case IDs describe the historical handoff catalog. Guest stay and
drawing are preserved legacy tasks, not substitutes for the current exercise
and personal-care tasks listed above.

| Case | Theme | Refined assets and final arrangement |
| --- | --- | --- |
| 9501 | Family trip / 가족 여행 준비 | Earlier four-bag definition; superseded for current visual work by living-room v3 above. |
| 9502 | Dinner table / 저녁상 준비 | A casserole, two plates, two spoons and bread; serving and cleanup items sorted into bins. |
| 9503 | Guest stay / 손님맞이 | Preserve the original guest-stay final-state objective and assets. |
| 9504 | Drawing / 그림 활동 준비 | Preserve the original drawing objective, including the actual activity book. |
| 9505 | Workspace relocation / 재택 작업 공간 이전 | Actual laptop, monitor, keyboard, mouse and dock; spare electronics and play materials sorted into bins. |

The separate [workspace v2 workflow](docs/workspace_reference_v15.md) develops preparation, transport, setup, use verification and physical cable cleanup. Its current native/reference/model evidence is reported there; historical9505 is preserved.

These historical cases retain their own definitions and provenance. Reusing
case IDs does not inherit old native instance handles, poses, seeds, or results.

## Historical dinner development and diagnostics

The earlier [dinner v8 reference](docs/dinner_v8_reference.md) portions soup into two
bowls while the pot stays on the stove. Either partner may deliver bowls or clear
tools; the actual reference has one delivery by each partner. One scripted run
completed272.6native seconds and2,757uncut frames. All six JSON checks and full
decode pass, with no model evaluation. Visible human/Spot path overlap remains
unresolved, so this is not a collision-free or general-ready release.

The historical [dinner v7 reference](docs/dinner_v7_reference.md) corrects actual rendered
ladle immersion, uses the human's physical pot handoff as a visual completion cue,
adds post-cooking tool cleanup, and synchronizes human/Spot walking joints with
travel. One scripted reference completed 260 native seconds and 2,631 uncut frames.
V7 model evaluation remains pending; its video contains no dynamic readiness text.

The historical [dinner v6 reference](docs/dinner_v6_reference.md) uses actual right-wrist
knife/ladle grips and authored finger curl, five per-ingredient4-second stirs,
separate25-second cooking and shared human material/setting transport. Its
complete scripted reference finished in168.696native seconds/1,718frames,
with model evaluation0 and operator hand-detail sources explicitly separated.

The previous [dinner v5 motion reference](docs/dinner_v5_motion_reference.md) raises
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
