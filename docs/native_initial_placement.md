# Case 9502: one initial-placement candidate

`benchmark/native_authoring/placement_9502_candidate.json` is a **pre-snap
proposal**, authored from the preserved actual Pro6000 scene/asset survey.
It is not a successful task episode, placement result or execution freeze.
Its new seed remains null.

The candidate links the actual native geometry, completed survey receipt,
raw manifest, frozen survey plan and external owned-process exit proof in
`benchmark/evidence/pro6000_9502_scene_survey_v1/`. The earlier complete archive
and 32-file audit are reused. Candidate authoring checks the five input-record
links it consumes, rather than rerunning that full audit or a simulator.

## Coordinate and geometry decisions

- The saved Magnum `Matrix4` iterable values are **columns**. Transposing them
  once gives the usual row-major multiplication matrix. All 19 furniture
  transforms agree with their separately saved translations; all 12 movable
  default-root transforms have identity rotation. Identity matrices alone were
  not used to infer the convention.
- Native visual AABBs match the saved cumulative visual-node bounds. Each
  movable also has a separately recorded collision AABB. The candidate uses
  the union of those two actual local boxes, retaining the loader's COM,
  source up/front, scale, margin and collision configuration.
- Each object has native-root quaternion `[0,0,0,1]`. Its initial Y is
  `selected_receptacle_world_bounds.max_y - union_local_bounds.min_y + 0.01`.
  The 1 cm is a declared pre-snap clearance, not a height sweep or source mesh
  adjustment. The native snap helper itself uses joined collision/render
  bounds for its base-height calculation.
- The bench receptacle has some vertical extent. Its world envelope top is
  used for the initial clearance; this does not claim that its entire contact
  surface is a flat plane.

Exactly one existing receptacle is fixed for each declared support. The
counter-53 choice is the kitchen island **top**, whose local Z axis becomes
world up in the recorded transform; the drawer receptacle is not substituted.
For `shelves_26`, receptacle suffix `.0001` is fixed. The higher `.0006` shelf
does not conservatively fit the actual bread collision depth; `.0001` was
chosen from the completed geometry record before any placement outcome.
The module never tries a different receptacle after failure.

Objects sharing a support form one lane along its longer world X/Z extent,
in the blueprint's object order, with fixed 2 cm gaps. The four counter-19
objects need approximately 1.04 m of its approximately 1.096 m lane; the three
counter-53 objects use approximately 0.74 m of its approximately 1.496 m lane.
These footprint checks are conservative authoring diagnostics. They add no
new full-footprint rule to the official native `on` predicate and are not
collision/contact or post-snap support proof.

## Next probe's limited authority

After independent review and a separate operator freeze with a fresh seed,
the probe may instantiate each object once, verify its fresh native bounds
and exact live receptacle, set its one declared kinematic pose, and call the
unchanged native `snap_down` **once** using that live receptacle's support IDs.
`max_collision_depth=0.01` is contact penetration tolerance, not maximum
vertical travel. `dbv` and `ignore_obj_ids` remain null.

A false snap or integrity failure stops the attempt and preserves remaining
objects as not attempted. No alternate pose, height, surface, geometry, asset,
seed or automatic retry is authorized. Recorded survey native IDs are evidence
only: the probe must resolve the new environment's actual IDs.

The candidate provides no post-snap goals, successful reference, native inside
or carry evidence. Environment steps, motors, model generation and optimizer
work remain outside this placement probe. A later twelve-object reference and
matched model evaluation still require their own validated task release.

The pure authoring module is `household_state_bench.placement_authoring`.
Eight CPU tests cover matrix convention, local-Z support planes, deterministic
poses/gaps, evidence links and rejection without fallback. They do not execute
native placement:

```sh
python -m unittest discover -s tests -p test_placement_authoring.py -v
```
