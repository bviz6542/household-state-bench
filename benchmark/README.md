# Benchmark

The [December pilot](evaluation/pilot_20261221/) contains the five evaluated
activities, selected records, replay controls and scoring code. Start there to
reproduce the results. The authoring status files describe individual frozen
blueprints separately from the pilot.

## Definition compiler

`scenarios/index.json` identifies current task authoring versions. Current 9501
is `scenarios/family_travel_packing_v2/definition.json`, with its checklist,
motion bindings and private human-order declarations. It replaces the old
two-bin interpretation; `hsb inspect 9501` displays the corrected public goals.

`definitions/` preserves the historical five-case design, source protocol anchors,
and expected public/private projections used by the portable compiler.

These are **blueprints**, not Habitat episode datasets. A definition with
`native_ready: false` cannot be launched as a native task. Case identifiers
9501–9505 describe the task family; they do not identify a historical run or
authorize reusing its seeds and results.

The package includes the same inputs as resources so CPU validation also works
from an installed wheel without the original author's directory tree. Edit the
repository definitions as the authoring input; keep the packaged resources in
sync and verify the source hashes before publishing a package. Use `--legacy`
explicitly when exporting that historical compiler's suite.
