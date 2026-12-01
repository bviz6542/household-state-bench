# Dinner V8 human motion profile: natural_v9

This opt-in authoring profile keeps the V8 dinner goal, five ingredients, shared serving/cleanup capabilities and the same native objects. It changes presentation/skill execution, not Qwen or a learned policy. It has no model calls or training. `legacy` remains the replay default.

The motion pipeline reuses Habitat reach data and the existing standing reach/interpolation helpers. For bimanual work, the full left/right SDK body samples are blended before independent arm fitting. A left-hand body offset by itself had put the other hand beyond the actual arm length. The new arm fit keeps a calibrated elbow hinge and pole, limits wrist twist, and reads anatomical wrist links separately from configured EEs. Finger presets are absolute and bounded, with a measured MCP grip and URDF-directed thumb opposition. These are authored kinematics, not skin contact or force simulation.

Human transport uses reach → verified same-object grasp → lift → actual travel → lower → verified release → retract. Knife and ladle work have the same explicit pickup and return phases. No work time is credited during those transitions. Full qualified work is latched while the completed tool is returned, but current support, empty-hand and same-object checks remain required for the final commit. The static wash also has a timed entry and return.

## Native authoring evidence (in progress)

The bounded `--setup-only --motion-showcase` renders are staged operator QA, with explicit initial actor/object placements. They are not full task episodes, model trials, or model inputs. Raw videos and failed attempts are preserved under Pro6000 `outputs/dinner_v9_motion_probe*` and local `build/dinner-reference/v9-motion`.

- Probe01/02: right-arm reach errors remained about13–22cm; small endpoint error/anatomy was not claimed. SDK request compensation alone did not solve the misplaced shared torso.
- Probe03: balanced body gave actual wash hand errors19/16mm and stir4.5/1.1mm, with the stir geometry gate true. The knife hand fitted but blade edge error87.8mm failed its physical gate; the old fixed tool-in-wrist rotation needed calibration. Portion and standalone pickup still failed.
- Probe04: fuller hand grip/knife calibration and pickup/return were rendered. The short reach transition exceeded the12cm-per-sample guard. These failures were retained; durations and reachable approach planning are being corrected without relaxing grasp/position checks.

A polished motion/profile or a successful complete V8 rollout is **not yet claimed** for natural_v9. The earlier V8 full reference is historical and does not verify these new motions. Full anatomy, contact/collision and additional human policies remain separate validation work.
