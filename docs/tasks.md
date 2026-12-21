# Five shared household activities

Each activity has a human-only process, shared object transports, and a terminal
condition. The robot's next action depends on work either partner may have
completed. For each scenario, the VLM receives an overview, human and robot
views, public rules, commands and recent feedback. The evaluator separately
reads native events, ownership and task state.

| Activity | Human activity | Available assistance | Implementation notes |
| --- | --- | --- | --- |
| Dinner preparation | Wash, chop, cook and portion soup | Supply ingredients, set the table, serve released bowls and clear tools | [V11 layout](dinner_dining_layout_v11.md) |
| Family travel packing | Pack four bags at the table | Stage bags, bring items and take finished bags to the entrance | [V21](family_livingroom_reference_concurrency_v21.md) |
| Home exercise | Perform a sequence of exercises | Supply equipment and put it away after final use | [Session workflow](exercise_session_workflow_v2.md) |
| Workspace relocation | Move work items to a new desk | Move unclaimed items and store unused equipment | [Dock route](workspace_dock_route_v7.md) |
| Evening hygiene | Wash, dry, change and rest | Bring a towel and clothes, return a released towel | [Towel placement](hygiene_v3_robot_towel_release.md) |

Use the [pilot methods and results](../benchmark/evaluation/pilot_20261221/)
for the evaluated conditions. Individual implementation notes document
specific components and may describe the stage at which they were authored.

## Authoring a variation

Start with the [task rules](task_authoring_rules.md), [visualization rules](visualization_rules.md)
and [checklist](templates/task_checklist.json). Keep the public mission separate
from the simulated person's private policy. A scripted demonstration establishes
one feasible path. Use new trials to evaluate a different policy or layout.

[Versioned definitions](../benchmark/scenarios/) and the [portable compiler](../benchmark/README.md)
have separate version identifiers. A case number alone does not specify a run.
