# Research scope

Can a robot keep track of what help remains useful while a person works?
Household-State-Bench examines pretrained VLM decisions in a shared household.
The human has a private policy and can take over unfinished work. The robot
observes the activity and its own feedback, without access to future actions.

The [five activities](tasks.md) and [December pilot](../benchmark/evaluation/pilot_20261221/)
are the current entry points. Measure task outcomes alongside human effort,
request errors and response to observable changes. Keep scripted references,
native execution interruptions and scored episodes distinct.

Follow-up experiments can vary human order and timing, then test inference-time
observation, memory or planning changes with matched budgets and repeated seeds.
Keep evaluator state out of model inputs. The pilot used pretrained models
without updating weights.
