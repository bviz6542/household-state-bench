# Dinner native v3: fixed crop did not change this action trajectory

The fresh native-v3 Qwen27B episode completed **64 verified action responses**
and ended at the decision limit with **0/1 task success**. It chose the same
64 action texts in the same order as the original v2 episode: three ingredient
deliveries, one rejected repeat supply, and 60 WAIT choices. It attempted no
table setting or pot delivery. This is a bounded task failure with a passing
execution/video audit, not an infrastructure failure.

| Measure | Original v2 | Fixed-crop native v3 |
| --- | --- | --- |
| Fresh seed | 104630001 | 104630002 |
| Authored human policy | private_dinner_priority_01 | same policy |
| Verified action responses | 64 | 64 |
| Task success | 0/1 | 0/1 |
| Format / inference errors | 0 / 0 | 0 / 0 |
| Ingredient deliveries completed | 3 | 3 |
| Rejected duplicate supply | 1 | 1 |
| WAIT / longest consecutive WAIT | 60 / 54 | 60 / 54 |
| Choices after recorded cooking completion | 13 WAIT | 13 WAIT |
| Robot table-setting / pot deliveries | 0 / 0 | 0 / 0 |
| Censored elapsed native time | 73.2 s | 73.2 s |
| Full decoded video frames | 763 | 763 |
| Provenance/video checks | 8 PASS | 8 PASS |
| Optimizer updates | 0 | 0 |

These are two episodes of one authored human policy, not two human strategies
or a benchmark success-rate estimate. The 500-native-second limit was not
reached; the 64-choice limit ended both runs. Failed, censored elapsed time is
not successful completion time.

## Input and controls

The [v3 protocol](../benchmark/scenarios/dinner_preparation_v4/inference_protocol_v3.json)
preserves the goal, role rules, twelve actions, 192 action tokens, latest eight
own ACKs, native clock and action budgets. It keeps the same frozen checkpoint,
runtime, independent human FSM and four setup-fixed native cameras. Each live
sample archives an untouched `source_v2/` packet with all four raw PNGs, original
composite, camera records and current pre-capture ACK prefix.

Only the observation format changes: the stove source's fixed center
`[200,200,400,400]` is enlarged to 600×600 in the right pane, with an explicit
display affine. The outside pixels and human/robot PNG bytes are preserved.
The public input description also declares this fixed crop factually. There
is no ready-based zoom, pot tracking, future human plan, task progress caption
or action advice. This is a separately versioned native sample, not a
PROBE_ONLY saved-frame packet. Its prelaunch review is expressly input
packaging QA, not a new full native-reference or contact-physics claim.

The [paired source audit](evidence/dinner_native_crop_v3_pilot_v1/actual/paired_input_action_audit_v1.json)
compares all 64 positions. Action text, tick, native time and full pre-query
own-ACK prefix match at all 64. The uncropped three selected PNGs, all four raw
native PNGs and camera records match at **63/64** positions; position 0 differs.
Thus the fresh-seed runs are not wholly pixel-matched. Their native videos also
have different byte hashes, despite identical decoded frame counts.

## Direct surface answers and action choices

The [earlier crop-only physical query](dinner_surface_crop_probe_v1_results.md)
returned PIECES/SMOOTH/PIECES/SMOOTH, agreeing with four frozen, nonblind
assistant references from two selected same-scene pairs. This did not carry
over to fewer WAIT choices in the native rollout.

For native-v3 decisions 50 and 51, a
[read-only pixel comparison](evidence/dinner_native_crop_v3_pilot_v1/physical_query_native_pixel_identity_v1.json)
confirms that all three decoded RGB images equal the physical probe's cases 03
and 04. The bird PNG byte hashes differ because of re-encoding; human/robot
PNG bytes match. RGB equality is distinct from PNG byte identity. The physical
question, context and 32-token budget also differ from the 192-token action
request. This is evidence about these recorded inputs and outputs, not access
to model beliefs, a generic perception score or proof of a unique planning
defect. Spontaneous state tracking, tableware grounding, role interpretation
and the eight-ACK memory remain possible problems.

The private retrospective event-prefix alignment places cooking completion at
60.1 native seconds. Decisions 51–63 occur at 60.2–72.2 seconds, after that event
is included in their saved prefixes, and all thirteen choose WAIT. Event index
and prefix boundary, rather than equal ticks alone, establish this alignment.
These private events were not added to model input.

## Execution evidence

Actual output: `outputs/dinner_qwen27b_native_crop_v3_pilot_v1`, Pro6000 physical
GPU0 only, with the parent retaining the shared kernel flock across model and
native lifetimes. The run used 54 source pins matching committed source
`ec8dd3afdd09acc9131b54d592877318046ad76c`. Controller 3952868, server 3952873
and native worker 3953600 were confirmed absent, final owned cleanup had no
errors, and the kernel lock was checked free. No unrelated process was signalled.

The native worker verified actual first/final v3 packets at decisions 0 and 63.
The [proof](evidence/dinner_native_crop_v3_pilot_v1/actual/episode/native_v3_first_final_input_proof.json)
checks original-v2 archive bindings and the fixed full-canvas reconstruction;
it does not claim per-pixel codec/frame alignment. The full 763-frame movie
decoded successfully. It displays operator views and progress separately from
the model's composite input, with the model controller identified.

The [64 original records and SHA manifest](evidence/dinner_native_crop_v3_pilot_v1/actual/SHA256_MANIFEST.json)
preserve raw summaries, analysis, source freeze, selected input/response
records, actor closure and first/final proof. Full image/request/response media
remain external with hashes. The descriptive analyzer ran once after closure;
raw replies were not repaired or reissued.

| Artifact | SHA256 |
| --- | --- |
| Actual summary | `688e1db3b1d48c8123b0a8d5a78468f5f875700698eb30aa9f3fa814e78ba732` |
| Descriptive analysis | `adb7be68051a02b921eef4e36ae7d2d24867483443b846a788cdaec5e6d267db` |
| Native v3 protocol | `e1e195d489368117c22005558865b56ff9c4510c40c71f7a21cd249dfbc1dd98` |
| Full native video | `d026a21bc1895d4a8915a9160c2402a5bfbecb86f36bfec4665745807647a3bb` |

Dinner now has two actual action-policy episodes, totaling 128 decisions, and
eight separate physical-surface questions. No SFT, RL or optimizer update was
performed. Other human policies, complete contact/collision/rights validation
and general `native_ready=true` remain outstanding. The next small diagnostic
will hold selected late-frame images fixed and examine the eight-ACK history
limit before another closed-loop condition is introduced.
