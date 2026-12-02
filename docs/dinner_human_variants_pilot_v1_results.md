# Dinner: different human schedules, identical Qwen action sequences

Two additional live, closed-loop Qwen27B pilots completed 64 responses each.
Both ended at the decision limit, with no format or inference errors. Across
all 64 positions, their action strings equal the completed native-v3 primary
pilot: supply three ingredients successfully, repeat one supply that is
rejected, and choose WAIT 60 times. The robot never selects table setting or
pot delivery. The longest consecutive WAIT sequence is 54 choices.

| Observation | Human 02: batch preparation | Human 03: alternate setting and preparation |
| --- | --- | --- |
| Fresh consumed seed | 104630003 | 104630004 |
| Actual model responses | 64 | 64 |
| Task success / termination | 0/1 / DECISION_LIMIT | 0/1 / DECISION_LIMIT |
| Robot ingredient deliveries | 3 | 3 |
| Robot setting / pot deliveries | 0 / 0 | 0 / 0 |
| Human ingredients washed / chopped / added | 3 / 3 / 3 | 2 / 1 / 1 |
| Human setting deliveries | plate_1, plate_2 | spoon_1, plate_2, bread_side |
| Cooking completion observed | 60.8 native seconds | No, by cutoff |
| Model choices after cooking completion | 12 WAIT | Not applicable |
| Censored native time | 73.2 seconds | 73.2 seconds |
| Full decoded video / execution checks | 763 frames / 9 PASS | 763 frames / 9 PASS |
| Training / optimizer steps | 0 / 0 | 0 / 0 |

The people actually follow different schedules. Human 02 washes the available
ingredients before chopping; Human 03 carries feasible settings between food
operations. Their states and images therefore differ even though the robot's
action sequence is identical. This records limited responsiveness in these
examples; it does not identify a unique internal cause.

The goal, independent human FSM, fixed-crop v3 observations, twelve static
actions, last-eight-own-ACK input, checkpoint, runtime, skills and budgets are
unchanged. Inference pauses the native clock. The private policy choice and
future human actions are not model inputs. Config-to-worker-to-native policy
binding is recorded in the new ninth audit check.

Policy-specific full scripted references for 02/03 were not validated before
these exploratory pilots. The primary-policy reference and shared setup
geometry were available. These runs are not a benchmark estimate or evidence
of generalization to unseen people. Passing execution/video checks does not
establish full contact physics or image-to-video pixel equivalence.

## Recorded behavior and next intervention

The repeated failure is the transition from ingredient delivery to the other
complementary jobs. Human 02 supplies another concrete example of waiting after
cooking has finished. Human 03 cannot be described as a post-cooking failure:
the episode stops before its cooking phase finishes. Both leave table-setting
work unattempted by the robot.

Current-task grounding, role interpretation, planning and feedback use remain
possible explanations. No reward or optimizer was used. The next experiment
is a small frozen-VLM action head trained on successful native demonstrations,
followed by an actual closed-loop evaluation. That training has not yet run.

Original summaries, descriptive analyses, selected input boundaries and raw
responses are in [the evidence directory](evidence/dinner_human_variants_pilot_v1).
Actual Pro outputs are `outputs/dinner_qwen27b_human02_pilot_v1` and
`outputs/dinner_qwen27b_human03_pilot_v1`. Both parents closed their own model
server and native worker; those recorded PIDs were checked absent. The shared
GPU0 kernel lock was subsequently free. No completed episode was rerun.

Full uncut local videos are `build/dinner-reference/human-variants-pilot-v1/`
`human02_qwen_actual.mp4` and `human03_qwen_actual.mp4`. These are Qwen failures,
not the scripted successful reference.

Dinner now has four completed action-policy episodes and 256 task decisions.
The saved-frame diagnostics below are counted separately.
