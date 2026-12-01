# Dinner Qwen pilot v1: actual first episode

**Qwen supplied all three ingredients, then mostly waited and did not complete
dinner.** This was one frozen-model episode on Pro6000 physical GPU0, private
human example `private_dinner_priority_01`, fresh seed `104630001`, using the
[v2 composite input](dinner_qwen_v2_pilot.md). It ended normally at the public
64-decision limit: **0/1 task completion**, no infrastructure error, no output
format error, no SFT/RL or optimizer update.

| Actual robot choices | Choices | Completed native outcomes |
| --- | ---: | --- |
| `SUPPLY_INGREDIENT tomato_a` | 2 | One success; one rejected duplicate while the human owned it |
| `SUPPLY_INGREDIENT tomato_b` | 1 | One success |
| `SUPPLY_INGREDIENT potato` | 1 | One success |
| `WAIT` | 60 | 60 completed wait intervals |
| Any `PLACE_SETTING` / `SERVE_POT` | 0 | No attempts |

The [original summary](evidence/dinner_qwen_pilot_v1/summary.json) records worker
return code 0 and `DECISION_LIMIT`. All 64 saved requests, responses and verified
decisions reconcile with 64 dispatched choices. The [episode audit](evidence/dinner_qwen_pilot_v1/episode/model_episode_audit.json)
passed all eight provenance/video checks, including **763 fully decoded frames**,
three model images from four native sources, paused inference-clock attestations,
source snapshots and owned environment closure. This audit passing does not mean
the household goal passed.

## Observed task progress

Native acknowledgements confirm three distinct robot ingredient deliveries.
The human washed, chopped and added all three to the same pot. Cooking started
at workflow time 52.0 s and the ready event occurred at 60.1 s. The human delivered
`plate_1` and `plate_2`; the other five settings and pot were not on the dining
table at cutoff. The robot transported no setting and never carried the pot.
The [native result](evidence/dinner_qwen_pilot_v1/episode/result.json) retains
the current support checks, human's unfinished work and robot in-flight state.

The observed **73.2 native seconds are censored elapsed time, not a successful
completion time**. The 500-second time limit was not reached; the decision
budget ended first. The successful 79.8-second scripted reference cannot be
compared with 73.2 as though the model completed faster.

## Waiting after the recorded cooking transition

The analysis aligns source event **index 169** (`meal_ready`) to each query's
saved pre-capture `ack_id` prefix. It does not compare equal ticks or use events
that happened after a query. Decisions **51–63** all include that event in their
prefix and all chose WAIT: thirteen choices from native time approximately
60.2 to 72.2 s. Their final wait completed at 73.2 s. The longest uninterrupted
WAIT sequence in the whole episode was 54 choices, following the rejected
repeat supply at decision 9.

Root inspected the actual saved composites at decisions 50, 51 and 63. The fixed
stove pane shows three coloured pieces at 50, and a smooth orange surface at
51 and 63. The public prompt explicitly defines that authored cooking visual
convention; steam is declared not to indicate completion. It contains the
whole dinner goal, seven setting IDs and both robot roles. These images contain
no READY/progress caption or future human plan.

This establishes the recorded appearance and selected actions, **not that Qwen
recognized the surface change or consciously chose not to help**. No reasoning
trace was requested. Small cue features, crowded projected labels, image
grounding, action planning and the last-eight-ACK memory remain possible factors.
The earliest ingredient delivery is absent from the feedback window by the
duplicate attempt; that coincidence is not proof of a memory cause.

A [four-question physical-surface probe](dinner_surface_probe_v1_results.md)
has now used two fixed before/after pairs to check a narrower observable distinction.
It returned SMOOTH_SURFACE in all four cases, including both coloured-piece
references; target-model recognition of the cue was therefore not established.
It changes the question contract, adds no task trials, and must be reported
separately from this episode. Neither it nor this one authored human example
supports a general benchmark, causal, RL or human-generalization claim.

## Frozen evidence and cleanup

The [manifest](evidence/dinner_qwen_pilot_v1/SHA256_MANIFEST.json) binds 43 original
transferred files, three selected input triplets (decisions 0/51/63), all 128
external request/response artifact hashes and the uncut video hash. Byte counts
and hashes were verified after transfer. The additional actual pre-ready input
at decision 50 is preserved separately for the surface probe. PNGs and full
request/response payloads stay in native outputs; JSON evidence/public prompts
are retained in Git. Local original media is under
`build/dinner-reference/qwen-pilot-v1/original`.

Controller `3868862`, server `3868868` and native worker `3869620` were actually
absent after completion. First/final owned cleanup receipts record no errors;
the shared GPU0 kernel lock was available. Unrelated processes were not signalled.
The original 48 launch source pins were held immutable throughout the episode.
Do not rerun this consumed seed or overwrite this baseline.

- Summary SHA256: `b9d1ea01b82e3bed4fe8d12d6457faefe988034029b15b25695a43f1e65d2fa1`
- Descriptive analysis: `6863d13176880c373eafaba688cf1c3bd21f68ec2aa228b9513c2acd3d8976ca`
- Model episode audit: `093ee0b5f81c2d7183ee7666559355fab937519b0acc101e49e927e7335b2d50`
- Full 763-frame video: `3978848ec959051c75023c8310390629fab1275585a2749ed219bf9b3bf39ee2`
