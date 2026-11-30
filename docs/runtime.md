# Native runtime integration status

The repository provides five revised **design blueprints** and the actual
historical native/Qwen implementation source. It does not yet provide authored
native episodes for the revised asset layouts. CPU validation is usable now;
fresh revised-suite native results are pending.

## Check source integrity now

From the repository root, with Python 3.10 or later:

```bash
python scripts/runtime_preflight.py
python scripts/test_runtime_tools.py
```

The first command hashes the 356 selected original files. It imports no
Habitat, Torch or Qwen implementation, starts no subprocess, and does not
initialize a simulator or assign a seed. `SOURCE_INTEGRITY_PASS` certifies
selected source bytes only. `new_suite_native_ready` remains `false`.

Optional external-snapshot path inspection:

```bash
python scripts/runtime_preflight.py --handoff-root /path/to/household-state-handoff
```

This checks named paths and exact upstream `HANDOFF_MANIFEST.json` bytes. It
does not execute that root, verify its complete asset dependency closure, or
test an installed interpreter. An optional `--json-out /new/report.json`
refuses to overwrite a prior report.

## Source provenance and dependencies

The original handoff is the user-provided file
[`1PDaZ_PZ6w4MqU2PMNtod19zTBpHQxa7A`](https://drive.google.com/file/d/1PDaZ_PZ6w4MqU2PMNtod19zTBpHQxa7A/view),
`habitat-hri-state-handoff-20261129.tar.gz`, SHA-256
`f8f9877ace6e6796931c8d6666ee1b0e5b95d473d01b567a9cd839f3e01886a8`.
It is an external input, not a Git-tracked archive. A collaborator needs access
to the original full handoff or equivalent correctly licensed dependencies.

For original-source inspection, the snapshot retains the local Python import
closure of the latest state runner and its native, camera, Qwen and audit
modules. It also retains the required historical worker/initializer, PARTNR
source/config subset, and simulation configuration. Every selected file matches
the original handoff manifest. `vendor/household_state/SOURCE_MANIFEST.json`
is the source inventory; it is not a dependency installer.

Separate native prerequisites are Linux, NVIDIA/EGL, Habitat-Sim, Habitat-Lab,
PARTNR, Python 3.9-compatible native dependencies, real house/agent/object
assets and navigation setup. Original recorded source revisions are:

| Dependency | Recorded commit |
| --- | --- |
| Habitat-Lab | `094d6be2f9d057e4781a68ae792132895fd4d3d0` |
| Habitat-Sim | `acbe6f4922e68145e401e55c30f9dfea460a3f24` |
| PARTNR | `ddfff19f4b6c098a31edea4d19e7b75db72433c2` |

The environment records under `vendor/household_state/environment/` describe
the original machine. Conda explicit URLs and pip editable paths are historical
references and must not be treated as a tested fresh-machine lockfile.

Preserve the full external `data/` closure and relative symlink targets. In
particular `data/hri-household-state/assets/files` links into themed and older
object trees; copying just the newest object directory is insufficient. Full
scene, collision/receptacle meshes, humanoid motion, Spot, metadata and original
native worker dependencies are separate inputs. Dataset/asset access rights
remain those of their respective sources. New selected assets are catalogued
elsewhere in this repository; that catalog does not replace the old scene tree.

## What is implemented in the original source

`StateEngine` in `scripts/state_native_runtime.py` executes shared `MOVE`,
`PACK`, `WAIT`, `FINISH` commands. `StateWorld` computes current support and
geometric containment and tracks contained rigid objects while a bin moves.
The human scheduler executes its four private priority actions, skipping
achieved ones and respecting current ownership. The robot receives current
factual mosaics and its own feedback, not the future human plan.

The Qwen implementation is `scripts/probe_household_state_qwen.py`. Its
`StateQwen.choose()` uses actual JPEG frames and a public-goal/action-menu prompt
with the local OpenAI-compatible HTTP server. It checks actual request/image
links and keeps raw responses. The saved model identifier is `qwen3.8-27b`,
checkpoint `Qwen/Qwen3.8-27B` revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. The local server additionally exposes
prompt/completion token IDs and a local model-root `download_provenance.json`;
a generic remote API is not automatically compatible. Original settings are
temperature 0, top-p 1, max output 256 and thinking disabled. An optional short
output sentence is not a hidden reasoning trace.

## New-suite integration gates

Before any revised-suite native run:

1. Author actual object instance handles, metadata categories, world poses,
   receptacles and a new episode dataset for the revised 12-object layouts.
2. Validate native COM/collision bounds, released support and nonoverlap,
   reach/grasp/release, actual inside predicates and bin carry relationships.
3. Preserve the exact 15 current final predicates, shared action capabilities,
   actor-free semantics, four private human priorities and public-only inputs.
4. Record a successful new native reference and freeze its source/assets,
   dataset, new seed and initial-state/camera evidence before robot evaluation.
5. Require matched native initial state and initial camera bytes for each
   reference/model comparison. Keep failures, pending actions and all actual
   ticks; do not label old results as revised-suite results.

The original `run_household_state.py` is retained unchanged. It defaults to
four jobs and distributes workers over GPU indices 0–3, and some source-hash
checks name an original absolute font path. **Do not invoke it unchanged on the
current machine or treat it as the new benchmark launcher.** A reviewed new
adapter is still needed to bind the new data paths, packaged font, output
directory, matched references, process ownership and a single physical GPU0.
Never patch the immutable source snapshot in place.

For this research workspace all actual model/native work must stay on NHN
physical GPU0 and run sequentially (one model and one native environment).
Keep model/system Python and native Python isolated. No setup/import command
in this repository starts another native job, retries a consumed seed, reloads
a teacher model, or installs a CUDA environment automatically.

The historical native runner's hash locks, launch behavior and four-worker
defaults are documented rather than silently changed. Its original results and
seeds remain external historical evidence; they are not new benchmark scores.
