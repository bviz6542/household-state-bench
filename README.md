# Household-State-Bench

[한국어](README.ko.md) · [Pilot results](benchmark/evaluation/pilot_20261221/) · [Task design](docs/tasks.md) · [Runtime](docs/runtime.md)

**Can a vision–language model keep track of what help is still needed as a
person works?** In Habitat 3.0 a simulated person and a Spot robot share a
home. The person can take over unfinished work. The robot chooses one skill
at a time, without access to the person's future actions.

## Five activities

| Scripted reference | Decision the robot faces |
| --- | --- |
| [Dinner preparation](https://youtu.be/uNRddMeNTwM) | Should I serve the soup, or is the person already carrying it? |
| [Family travel packing](https://youtu.be/IEX_gmde4fc) | Should I supply a missing item or move a finished bag to free space? |
| [Home exercise](https://youtu.be/OG2YzC-UUvA) | Is this a rest between sets, or can I put the equipment away? |
| [Workspace relocation](https://youtu.be/-IehxD0hzYw) | Which items still need moving to the new desk? |
| [Evening hygiene](https://youtu.be/jMx24bNLTDY) | Is the towel still in use? Could I bring clothes instead? |

## December 2026 pilot

We evaluated Qwen 27B, Kimi-VL and GPT-6 Astra across the five activities.
All 15 selected episodes finished, including two verified packing replays.
In three, the person made every transport. Of 15 reviewed changes, six
received an appropriate response, seven went unanswered and two occurred
after the robot ran out of decisions.

[Eight measures and results](benchmark/evaluation/pilot_20261221/episodes.csv) ·
[Transition annotations](benchmark/evaluation/pilot_20261221/transitions.csv) ·
[Dinner comparison](benchmark/evaluation/pilot_20261221/dinner_comparison.csv) ·
[Replay controls](benchmark/evaluation/pilot_20261221/packing_replays.csv)

These are descriptive observations from one home, with one selected episode
per pairing. The [methods](benchmark/evaluation/pilot_20261221/README.md)
explain the human-controller correction, retry rules and differences in
execution conditions. The videos above show scripted demonstrations.

## Verify results locally

From a checkout, Python 3.10+ can recompute the table without downloading
scene data or model weights.

```sh
python benchmark/evaluation/pilot_20261221/rescore.py
```

For the CPU authoring tools and test suite, use a virtual environment.

```sh
python -m pip install -e ".[authoring]"
hsb validate
python -m unittest discover -s tests
```

These commands check the records and software contracts. Running a new
episode requires the [native environment](docs/runtime.md), scene assets
and model access. The portable case compiler and legacy IDs are described
in [benchmark/README.md](benchmark/README.md).

## Project guide

- [Research scope](docs/research_scope.md) and [scenario definitions](benchmark/scenarios/)
- [Task authoring](docs/task_authoring_rules.md) and [camera rules](docs/visualization_rules.md)
- [Pilot operators](benchmark/evaluation/pilot_20261221/operators/README.md) and [contributing](CONTRIBUTING.md)
- [Assets](docs/assets.md), [license](LICENSE.md) and [third-party notices](THIRD_PARTY_NOTICES.md)

Imported sources and assets retain their original terms.
