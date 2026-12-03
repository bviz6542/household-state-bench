# Dinner V11 physical layout correction

The preserved Qwen V2 run (seed115700002) stopped while its human partner held
the second filled soup bowl. Its recorded seven-setting state left no pair of
positions for the existing two conservative bowl envelopes. The original7x7
sampler,40mm planning clearance and25mm reservation padding are retained.

The opt-in `inset_columns_v11` profile changes the dining destination X offsets
of the two plate/spoon/napkin columns from +/-0.23m to +/-0.21m. The existing
transport carries each setting to its prospective target. Object sizes, source
locations, work requirements, actor capabilities, human policies, observations,
action grammar and timings retain their current definitions. Existing runs use
`original_v9` by default. Released objects are never moved to repair a run.

The recorded geometry, translated by the declared20mm offsets with all shapes
and guards fixed, admits110 ordered two-bowl pairs including the original
reservation padding. The old geometry admits zero. This is a CPU geometric
regression: new human/robot release rotations, navigation, support and final
current-state completion require a fresh native reference before Qwen evaluation.

Run the revised reference with `--dining-layout-profile inset_columns_v11`.
Freeze that profile and a fresh seed in the normal owned GPU0 run. Preserve the
earlier interruption. A complete native reference and its closed original movie
remain pending until actual execution; no new model result is claimed here.
