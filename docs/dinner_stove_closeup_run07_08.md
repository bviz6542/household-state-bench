# Dinner run07/run08: a readable operator-only stove source

**The additional fixed close-up shows the cooking-stage change. The original
three model views still do not.** This is native camera QA, not a Dinner VLM
result or a validated model-input composite. Dinner model calls/training remain
zero and `native_ready=false`.

After the [whole-task camera search failed](dinner_camera_selection_run06.md),
the only new condition was a separate fixed stove camera for operator QA.
The original bird/human/robot pixels and their three-camera metadata contract
were not replaced with an inset. Actors, placements, food appearance, same pot,
5/4/8-second work durations and the primary human policy were unchanged.

| Actual execution | Fresh seed | Owned PID | Outcome |
| --- | ---: | ---: | --- |
| `dinner_v4_stove_closeup_setup_run07` | 104620010 | 3836294 | Setup only; 2/9 geometric candidates passed |
| `dinner_v4_stove_closeup_run08` | 104620011 | 3837333 | Complete; 79.8 simulation seconds, 829 decoded frames, all ten independent checks passed |

Both owned environments closed, both PIDs were absent, and the shared physical
GPU0 kernel lock was available after completion. No other process was signalled.
The full encoded movie retains the original viewer composition; it does not
contain the new close-up source.

## Fixed setup rule and actual selection

The nine authored candidates use the public XZ direction from stove toward
input counter, distances 0.5/0.9/1.4 m, and **world Y** 1.8/2.0/2.2 m. The target
is the setup pot contents-plane center. Candidate 4 was selected in both runs:

- Eye: `[-10.70460811901622, 2.0, -0.9203665448489556]`
- Target: `[-11.40459156036377, 1.1075918674468994, -0.35466063022613525]`
- Actual resolution: 600×600; nominal contents-plane span: **35.3073×24.9030 px**.

The selector required padding, minimum plane span 24 px and all nine native
content rays clear. Only the same pot's convex collision proxy was excluded;
stage, hood and actors remained blockers. Every actual candidate PNG, its
SHA256, actual matrices and ray hits were preserved, including rejected
candidates. Selection did not advance native time. The selected eye/target
stayed fixed afterward, without following the pot, the person or readiness.
The 24-pixel engineering gate is not a readability certificate.

## Actual pre/post originals

| Source pair | Tick / frame ID | Native time |
| --- | --- | ---: |
| Before ready | 600 / 600 | 59.999999999999325 s |
| First recorded ready | 601 / 601 | 60.09599999999932 s |

The close-up was captured at each original frame's actual instant. The previous
frame buffer retained its original pixels; it did not render the pre-ready
view retrospectively. Each separate close-up metadata file hash-binds its
original three-view metadata and PNG. Root verified all twelve transferred
pre/post files, same tick/time/frame associations and unchanged close-up
eye/target. Phase names are operator sampling labels, not public model text.

Root inspected both close-up originals. A second assistant independently
inspected all eight originals, with known phase names; this was a **non-blind
qualitative review**, not human GT, a recognition-accuracy test or a model call.

| Actual view | Observed contents change |
| --- | --- |
| Original bird | Pot remains very small and partly hood-obscured; contents not readable. |
| Original human | Person is away at the dining area; pot absent. |
| Original robot | Island/robot framing; stove edge only, contents not readable. |
| Additional operator close-up | Three small coloured pieces on orange soup before; smooth orange surface after. Difference readable in these two originals. |

The helper retains the same pot and decorative native IDs. The cooked visual
is semantic preparation, not simulated heat/fluid physics. These observations
establish readability only in this extra raw source at this sampled boundary.

## Remaining model-input work

Do not silently substitute this source into the existing v1 protocol. A future
inset condition has **three model images and four native camera sources**.
Keep raw overview and close-up separately, and record the composite as another
file with both actual matrices, source hashes, fixed panel rectangles and
resize transforms. Preserve overview coverage rather than covering a task
station with the inset. A smaller inset reduces the measured 24.903-pixel
minimum span; review the final composite and actual processor-resized image,
not just the 600×600 source. No READY caption or readiness-triggered zoom is
permitted. Camera/cue/actor/action conditions otherwise stay unchanged.

The [public twelve-action client/exporter](dinner_qwen_protocol.md) and CPU-only
`DinnerActionDispatcher` are prepared. The dispatcher does not choose an action
or filter candidates; accepted transport requests produce no success ACK until
the existing native proof gate completes. The native model hook and a reviewed
composite protocol are still pending. Neither CPU tests nor this scripted
reference may be counted as Dinner model performance.

Engineering runs now total **eleven**: three setups, six full references with
the same primary human policy, and two intentional 25-second camera probes.
The 9/48 camera candidates are not task episodes or human strategies.

## Original evidence

[Run07 SHA256 manifest](evidence/dinner_stove_closeup_run07/SHA256_MANIFEST.json)
binds 21 original files; [run08 manifest](evidence/dinner_stove_closeup_run08/SHA256_MANIFEST.json)
binds 30 originals plus the external full-video hash. All transferred file byte
lengths and hashes were verified. Git preserves JSON metadata; PNG media remains
under local `build/dinner-reference/stove-closeup-run07/original` and
`build/dinner-reference/stove-closeup-run08/original` and the native outputs.

- Run08 independent audit: `1e537ab5ec3a7e9651a25e5e19f548e10175109e82fba8370eb56c465605617c`
- Run08 execution freeze: `d2eb38328dacb81117c279c1bb5149dcceb534ade94d9bcc06e17ede9061285a`
- Full 829-frame video: `193d07abfbf064f40950bebe08b4ff4fde57601ace4e610fd4aaf509d1abca2c2`
