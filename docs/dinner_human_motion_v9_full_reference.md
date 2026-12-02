# Complete dinner reference with revised human motions

The revised preparation motions completed one continuous V8 dinner reference
on Pro6000 physical GPU0. The person and Spot prepared five ingredients, served
two soup bowls, set the table and cleared the knife and board. This is a
scripted simulation reference with zero model requests or training, not a Qwen
evaluation result.

## Actual execution

| Field | Observed result |
|---|---|
| Output | `outputs/dinner_v9_reference_run12` |
| Seed / runtime source | `104730112` / `320293e` |
| Human policy | `private_dinner_priority_03` |
| Motion profiles | `natural_v9` preparation / `legacy` serving |
| Task status | `complete`, `success: true` |
| Native / workflow time | 533.896 / 533.900 seconds |
| Full movie | 5,370 frames, 10fps, 537.0 seconds |
| Owned environment/processes | closed; native PID 959728 and parent PID 959077 exited |

The terminal native observations verify nine released table objects: seven
settings and two filled soup bowls. All five ingredients were washed, chopped,
added and stirred; the same pot remains on the stove. The knife and board are
on their sink-side supports, both actors' hands are empty, both source
containers are closed and no transport or container claim remains.

The full movie decodes without errors. Its 5,340 live frames contain every
control tick from 0 through 5339, with native increments of 96–104ms; 30 additional
frames hold the final state. No live time frames were cut. The requested
Downloads copy is `hri-dinner-v9-human-motion-full-20261202-v1.mp4` (8:57).
The original movie and14 selected review PNGs remain under
`build/dinner-reference/v9-motion/full112/original` and the Pro output above.

## Motion and placement changes

Human pickup/place reuse the existing Habitat reach motions, with visible
reach, same-object grasp, lift, lower, release and retract phases. A timed
return to standing prevents a low-shelf pickup posture from persisting during
walking. Preparation uses calibrated elbow direction, wrist limits, stronger
tool grips, a raised knife hand and separate left-hand material support. Washing
uses measured reachable sink stances and bimanual geometry. Tool entry and
return do not earn cooking/work time.

The fixed far-table bowl coordinate was unreachable by the human. Bowl
placement now chooses a free point in the same dining-table goal region for
either actor, preserving existing role permissions. Planning reserves space
for payload rotation, control error and concurrent destinations. The actual
released footprint, clearance and native support are rechecked; a human-released
object is not moved to repair a failed placement. Spot retains its existing
kinematic/oracle placement abstraction.

Before the full run, staged probe24 verified both human bowl pickup/place
primitives: same IDs, real grasp/release, completed retract, native table support
and actual clearance. Its14 native seconds/152 encoded frames include explicit
operator actor setup and do not establish walking or whole-task success.

## Visual review and limits

Root and a separate assistant inspected selected actual full-run PNGs. The
final two filled bowls and table setting are visually readable, and stirring
shows a continuous arm silhouette with the ladle shaft entering the soup.
The whole video remains available for judging transitions.

The main human camera still crops some chopping hand/blade detail, and washing
hands are small or occluded. The left stirring hand can look flat behind the
pot. Fine finger/skin contact, every-frame anatomy, dynamic inter-actor collision
and fluid behavior are not certified by the native goal or sparse image review.
The 35.4-second probe13 closeup is a separate staged preparation test, not a
replacement for this full execution. Legacy serving anatomy and other human
policies still need their own validation; general `native_ready` stays false.

[Original records and derived timeline check](evidence/dinner_motion_connection_v9/full112/)
preserve the task result, native terminal evidence, cleanup, motion/placement
records and full-movie decode report. The [motion development record](dinner_human_motion_v9.md)
retains earlier failures and their scope.
