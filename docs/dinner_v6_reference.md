# Dinner v6: actual tool grip, stir after each add, and shared transport

The latest complete scripted reference is Pro6000 GPU0
`outputs/dinner_v6_motion_run03`, seed `104690003`, source `c15df04`.
All five foods were prepared, individually stirred after addition, and cooked
in the same pot before delivery. Native work took **168.696 seconds**; the
complete **1,718-frame / 10 fps** movie includes the initial frame and a
three-second final hold. Every encoded frame decoded without errors.
This is a scripted motion/workflow reference, not a Qwen evaluation.

**Later correction:** the [V7 native geometry inspection](dinner_v7_reference.md)
found a 13.55cm offset between the ladle drawable and rigid-body frames. V6's
body-frame immersion audit did not establish rendered soup contact. Its original
artifacts remain unchanged; V7 measures the actual rendered bowl and surface.

## Corrections to the previous version

The prior knife attachment placed its origin at the hand although the actual
handle centre was mesh-local `(-0.047,0,0)`. It also left native grasp ownership
on the food. V6 releases the food onto the supported board and grasps the knife
with the actual right-hand native grasp manager. The wrist-to-handle transform
is fixed, the right fingers curl using 15 discovered spherical joint channels,
and four native IK poses provide a 3 cm / 1.4 second chopping cycle. The left
support hand remains separate. The tool is released before another transport.

Native inspection exposed another distinction: the humanoid's original EE1
link39 is `right_index1`, not the wrist. During tool work only, V6 selects the
actual `right_wrist` link, then restores the original EE mapping after release.
Neither historical v4/v5 evidence nor the original URDF is changed.

The ladle also uses a fixed palm-to-handle transform, actual right-wrist grasp,
authored finger curl and precomputed wrist IK. It is no longer presented beside
an open hand. Four native arm poses produce the original circular stirring
path. Tool ownership and measured geometry gate actual work time.

## New task flow and actual contributions

Each successful ingredient addition starts a separate **4-second qualified
stir**. The person cannot wash, chop or transport simultaneously. After releasing
the ladle, the person resumes available work. The final fifth short stir is
followed by a separate **25-second cooking interval**.

| Ingredient | Workflow add/stir start | Stir finish |
| --- | ---: | ---: |
| Tomato B | 46.7 s | 50.8 s |
| Potato | 78.2 s | 82.3 s |
| Tomato A | 94.3 s | 98.4 s |
| Carrot | 110.3 s | 114.4 s |
| Onion | 126.5 s | 130.6 s |

Those workflow intervals include initial tool setup that is not credited as
work. Each native start/finish pair independently spans exactly four qualified
seconds. Final cooking starts at workflow130.6 s and becomes ready at155.7 s;
its native grasped-stir interval is130.696–155.696 s.

Both people and Spot can fetch refrigerator ingredients and carry table items.
With authored policy03 in this actual reference, the person fetched Tomato B
from the refrigerator and delivered `spoon_1`, `plate_2` and `bread_side` to the
table, in addition to all food preparation. When no food is available to
process, an available refrigerator supply takes priority over standing idle.
The robot delivered the same cooked pot and the remaining settings.

Shared-container proof belongs to each transport's actual close-before-departure
event. Another actor's later legitimate reopening does not invalidate that
completed closure. Current and terminal door states are separately retained.

## Video and inspection

Local movie: `build/dinner-reference/v6-motion/run03/dinner_v6_actual.mp4`.
Downloads copy: `hri-dinner-v6-per-ingredient-stir-20261201-v1.mp4`.
Look around42 seconds for chopping,47 seconds for the first short stir, and
131–156 seconds for final cooking. Nothing is cut or sped up.

Two additional fixed native work-detail cameras are selected at setup from
public station geometry. They are operator-only sources, displayed as an inset;
the original views are retained. The knife detail shows the handle, fingers,
blade and separate left hand. The main human view shows the closed ladle grip.
The stir closeup remains partly arm-occluded: its visibility is **not** declared
passed. No model input/readability result is inferred from this operator review.

[Results](evidence/dinner_v6_motion_run03/actual/result.json),
[actual events](evidence/dinner_v6_motion_run03/actual/events.json),
[knife samples](evidence/dinner_v6_motion_run03/actual/chop_motion_audit.json),
[ladle samples](evidence/dinner_v6_motion_run03/actual/stirring_audit.json),
[independent8-check report](evidence/dinner_v6_motion_run03/actual/independent_v6_json_audit.json)
and [full decode](evidence/dinner_v6_motion_run03/actual/video_decode.json)
are preserved. Metadata JSONL files are losslessly compressed in the evidence
folder. Current CPU tests:636 passed; the10 existing required CPU CLIs also
passed during integration.

## Scope and preserved attempts

- Run01 stopped on a shared-container acknowledgement bug before knife work;
  its source, seed and failure are retained.
- Run02 completed the new flow before the final ladle-grip/detail-camera update.
  Its initial checker rejected native/workflow clock differences and alternating
  0.096/0.104-second frames. The original failed report is retained alongside a
  new report that explicitly allows the simulator's8ms physics quantization.
  Raw timestamps are unchanged; the4/25-second phase checks remain strict.
- Run03 used that clock contract and completed with the improved ladle grip
  and operator detail sources. Both complete references use the same authored
  human policy; they are not two human strategies or generalization trials.

The new14-action model protocol is still pending, `model_runs=0`, training0,
and broad `native_ready=false`. Full collision/contact certification and
physical cutting, heat or fluid simulation remain outside this validation.
Original Qwen27B v4 results keep their original inputs and meaning.
