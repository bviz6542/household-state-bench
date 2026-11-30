# Immutable runtime source snapshot

These files are byte-identical selections from the user-supplied
`habitat-hri-state-handoff-20261129.tar.gz` archive. `SOURCE_MANIFEST.json`
records every selected file's original relative path, size and SHA-256.

This directory is provenance and an integration reference. It is **not** an
installed Habitat environment or a native episode dataset for the refined
suite. The legacy entry point includes historical defaults and paths. Do not
execute it as a new-suite runner. See [runtime integration](../../docs/runtime.md).

The new benchmark definitions and package live outside this directory.
Do not edit these pinned sources to develop the new benchmark; adapters should
live outside the snapshot and carry their own source manifest.

## Included implementation

- `scripts/state_native_runtime.py`: real native `MOVE`/`PACK`, current support
  and containment predicates, carrying relationships, private human scheduler.
- `scripts/state_native_worker.py`: native loop and actual state/video recording.
- `scripts/state_native_initialize.py`: PARTNR/Habitat initialization.
- `scripts/state_benchmark_contract.py`: current final-state evaluation and
  privileged reference policy (not an equally informed robot baseline).
- `scripts/state_observation_image.py`: factual-caption three-view observations.
- `scripts/probe_household_state_qwen.py` and `household_long_qwen.py`: actual
  local Qwen HTTP requests and output/input evidence checks.
- `HRI_worker_Qwen_reproduction_source/tools/`: original surface worker and
  initializer sources requested for reproduction.
- `HRI_worker_Qwen_reproduction_source/third_party/partnr-planner/`: pinned
  PARTNR source/config subset, with its original MIT `LICENSE`.
- `environment/`: exact upstream environment records. These are historical
  references, not a portable lockfile or an installer.

## Rights and exclusions

Retain upstream notices, in particular the PARTNR MIT license under its own
directory. The supplied archive does not establish a separate broad license
for its custom experiment scripts; their original authors' rights remain.
The repository's own license does not relicense this snapshot. No claim of
public redistribution clearance for all source or assets is made.

No pretrained weights, private credentials, run outputs, datasets, scene/agent
assets, Habitat-Lab/Sim source checkout, virtual environments or model server
environment are included here. Native dependencies must be provided separately
under their original terms. Selected source SHA checks do not assert that every
file in the 1.89 GB original archive was independently rehashed.
