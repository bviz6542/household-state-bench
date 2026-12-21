# Development

Use Python 3.10+ in a virtual environment. The optional authoring dependencies
include NumPy and Pillow.

```sh
python -m pip install -e ".[authoring]"
python -m unittest discover -s tests
python benchmark/evaluation/pilot_20261221/rescore.py
hsb validate
hsb assets verify
python scripts/validate_dinner_draft.py
python scripts/runtime_preflight.py
```

These CPU checks cover source contracts and the archived episode table. See
[CI](../.github/workflows/) for the complete command list. Running Habitat
requires [additional dependencies](runtime.md).

Keep scenario definitions synchronized with packaged resources. After editing the versioned definitions,
run `python scripts/sync_scenario_resources.py` and review the resulting changes.
See [contributing](../CONTRIBUTING.md), [task design](tasks.md) and
[release gates](readiness.md).
