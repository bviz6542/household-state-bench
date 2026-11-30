# Native authoring: asset and support evidence

Status: **CPU geometry inspection complete; no new native placement or task
has been validated.** The first native survey should use case **9502** and
inspect the source scene and one object template at a time at the origin.
It must not execute a packing or collaboration rollout.

The machine-readable record is
[`benchmark/native_authoring/asset_geometry.json`](../benchmark/native_authoring/asset_geometry.json).
It contains:

- 39 unique asset bindings: 36 ordinary templates and 3 original bin variants;
- exact configuration, render and collision payload paths, SHA256 and sizes;
- actual static GLB/OBJ vertex bounds, with glTF node transforms decoded;
- source configuration declarations, including scale, up/front, rotation and
  explicit or missing COM fields;
- the mapping of every object in all five cases to its requested initial
  support and final primary relation;
- 23 requested original furniture locations: filtered-support meshes were
  available for 20; the original detailed static audit of 10 furniture types
  is also retained.

Eighty selected archive payloads were read and matched to the previously
pinned handoff manifest. The complete archive SHA is reused from the earlier
verification; this step did not re-download or hash every archive member.
Included repository payload hashes were also checked before inspection.

## What these bounds mean

`raw_mesh_geometry` and `raw_collision_geometry` describe actual source
positions, not accessor min/max guesses. The GLB reader applies parent/child
TRS or column-major node matrices and declared integer POSITION quantization.
The small bread and spoon render meshes use quantized unsigned-short
positions plus node scaling; treating those stored integers as metres would
be wrong. OBJ vertices remain in their source frame. No resizing, centering,
collision substitution or height adjustment was performed.

These values **are not yet the Habitat rigid object's local AABB**. Habitat
object-template orientation, implicit COM/recentring, collision-shape handling
and the installed loader must be inspected directly. Most ordinary object
configs omit explicit COM. Several Google source assets have Z-oriented
geometry and up/front declarations; the plate, for example, is thin along
source Z, not source Y. An explicit `rotation` field is recorded without
assuming how the installed loader interprets it. The orange figurine also
retains its original uniform scale of approximately 0.999095.

The original open bins retain their exact meshes, explicit COM `[0,0,0]`,
scale, margin and collision settings. Their declared dimensions are:

| Bin template | Outer width × height × depth (m) | Declared interior dimensions (m) |
| --- | --- | --- |
| `HriStateBlueBin` | 0.90 × 0.38 × 0.32 | 0.87 × 0.365 × 0.29 |
| `HriStateBlueBinSmall` | 0.46 × 0.38 × 0.32 | 0.43 × 0.365 × 0.29 |
| `HriStateOrangeBin` | 0.46 × 0.38 × 0.32 | 0.43 × 0.365 × 0.29 |

The compact blue template belongs to case 9503. A scalar size comparison alone
does not prove the native inside predicate, non-overlap or carried contents.

## First candidate: case 9502

This case has six loose dining instances on existing `table_32` and two
unchanged open-bin profiles. It avoids introducing the large travel bags or
workspace devices into the first scene-authoring pilot. There is no newly
established success rate or preferred robot/human division.

The relevant raw source-frame extents are below. Plate and spoon rows each
represent two future instances of the same exact template.

| Template | Render X × Y × Z (m) | Separate source collision X × Y × Z (m) |
| --- | --- | --- |
| Casserole | 0.27709 × 0.13629 × 0.21510 | Full exact bounds in the JSON record |
| Plate | 0.27449 × 0.27397 × 0.03330 | Full exact bounds in the JSON record |
| Spoon | 0.04151 × 0.01648 × 0.20639 | 0.04237 × 0.01832 × 0.20745 |
| Bread | 0.13472 × 0.15421 × 0.32718 | 0.14146 × 0.15909 × 0.33108 |
| Bowl | 0.11349 × 0.11490 × 0.06186 | Full exact bounds in the JSON record |
| Mill | 0.05395 × 0.15968 × 0.05356 | Full exact bounds in the JSON record |
| Soap | 0.10200 × 0.15200 × 0.10400 | Full exact bounds in the JSON record |
| Sponges | 0.07015 × 0.12575 × 0.01875 | Full exact bounds in the JSON record |

The original static support audit reports a rectangular table-32 top of
**1.6228 × 0.9116 m**, source world height approximately **0.76200047 m**.
Its source local X bounds are ±0.8114 and Z bounds ±0.4558. Those are useful
authoring references, not a requirement that every object footprint be fully
inside a broad furniture AABB.

The JSON includes a documentation-only six-item local slot example with X
centres `[-0.5, 0, 0.5]` and Z centres `[-0.22, 0.22]`. It assigns no world
poses, object Y values, native handles or episode seed. It also does not
prescribe the order of actions. Before using any such point, survey the
actual requested support/receptacle and the object's native lower AABB face.

The original archive has no matching filtered-support mesh record for
`counter_53`, `chest_of_drawers_61` or `stand_55`. Their source alias/handle
bindings are present, but the installed native furniture and receptacles
must supply the missing evidence. For case 9502, `counter_53` is therefore an
explicit initial-support unknown, not a reason to silently move items to a
different counter.

## Fixed next steps

1. Check exact source scene/furniture bindings and instantiate one pinned
   template at a time at the origin. Record actual native local bounds,
   COM and collision metadata, then remove the temporary instance.
2. Preserve all source meshes, configuration bytes, scales and declared
   requested supports. No alternate height, surface, template or seed search.
3. Use the measured native lower face and the selected actual support plane
   for a separately declared placement. Keep unsupported results as evidence.
4. Freeze new poses and episode seed only after the authoring evidence has
   been reviewed. Validate released support/non-overlap, grasp/release,
   reachability, actual bin inside predicates and carried contents before a
   reference/model rollout is called valid.

The official `StateWorld.supports` parent/downward-ray predicate remains
unchanged. Static source AABBs, including a wide bin's possible tabletop
overhang, do not add a new full-footprint support gate. This inspection neither
proves nor disproves the old reference trajectories. It has no model calls,
native steps, packing commands, learned updates or consumed episode seeds.

## Reproducible CPU checks

The parser is `household_state_bench.geometry_inspection`; eight focused tests
cover float positions, nested matrices, quaternion rotation, strided integer
quantization, signed normalization, OBJ finiteness and malformed/sparse/cyclic
inputs:

```sh
python -m unittest discover -s tests -p test_geometry_inspection.py -v
```

These parser tests establish coordinate decoding and failure boundaries. They
do not replace a native scene or object-template survey.
