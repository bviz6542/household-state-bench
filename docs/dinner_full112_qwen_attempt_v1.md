# First full112 Dinner attempt: preserved pre-query interruption

Later status: the[separate actual V2 episode](dinner_full112_qwen_actual_v2.md) received64 model responses, then ended in an unscored human placement interruption. The following V1 zero-response record is retained unchanged in its raw snapshot.

The first new attempt initialized Habitat and closed its environment, but sent **zero model requests**. Its input-export boundary raised `ValueError('Three finite native coordinates required')`; it remains `UNSCORED_RUNTIME_INTERRUPTION`, not a model task failure.

Saved original records contain the error representation, not the original inner stack. Source inspection establishes that the new region map retained NumPy scalars while the existing strict exporter requires builtin finite numbers; the older bridge already converted them. The separate[V2 binding](dinner_full112_qwen27b_v2_binding.md) changes numeric representation only and preserves V1 raw/source/consumed seed. V2 is source/CPU prepared; a successful new actual model run is not claimed here.

Full112 reference, five ingredients/seven settings/two bowls/two cleanup tools, private03, motions,900-second horizon and64 choices remain unchanged. The gallery includes the earlier V4 model movie explicitly as historical, not a full112 result.

[Closed raw index](evidence/family_dinner_latest_qwen27b_v1/manifest.json) · [Gallery](scenario_gallery_20261203_v1/README.md).
