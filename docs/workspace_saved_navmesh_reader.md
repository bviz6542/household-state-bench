# Fixed saved-navmesh geometry reader

The [reader](../scripts/read_workspace_saved_navmesh_geometry_v1.py) completed
one fixed-file read after source and frozen-plan review. It extracted 1,008
finite vertices and 336 triangles from the saved mesh. The input bytes matched
before and after. The [actual evidence packet](https://github.com/bviz6542/household-state-bench/tree/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/workspace_saved_navmesh_reader_actual_v1)
records the run, transport checks, independent consistency note and actual exit.
The earlier source-only checkpoint is retained separately.

Its only input was the 26,484-byte mesh saved by the completed fixed-front
diagnostic, SHA256 `62bdf24b644cd40e9be655d362353760e1319081d0dfd09ce728af9ce80f727f`.
The reviewed native3.9 call graph constructed one PathFinder, loaded that file once
and retrieved its complete triangulation once. It creates no environment,
Simulator, renderer, episode, model or seed and performs no new snap/path query.
These are source-call-graph limits, not a runtime-wide import-side-effect trap.

Exact SDK files and genuine installed descriptors are checked before reading.
The current official [PathFinder API](https://aihabitat.org/docs/habitat-sim/habitat_sim.nav.PathFinder.html)
is only an interface reference; the actual installed descriptors and three SDK
file hashes were captured by this run. The independent note checks saved JSON
counts, bounds and indices, rather than loading the SDK again.

A separately reviewed ROOT parent used the frozen fixed-file plan and inherited
global GPU0 lease. Parent 3962346 and reader 3962353 both exited; the shared flock
was available afterward. This completed diagnostic must not be repeated.

A subsequent local CPU diagram overlays the original requested and snapped
points on these triangles. Its floor-layer filter is for display only; all raw
triangles remain preserved. It shows the new-desk endpoints outside the saved
floor triangulation at those locations. Query arrows are snap displacements,
not actor trajectories, and furniture body origins are not obstacle boundaries.
The diagram does not identify which object or construction decision caused the
gap. New-desk device yaw has not been measured: the initial devices are still
at the old desk, and the transport path preserves the grasped orientation.

There was no new environment, scene, renderer, episode seed, snap/path query,
actor movement, task video or model call in this reader or diagram. Extracting
the saved triangulation does not validate a changed layout or complete the
workspace task. See the [source packet](https://github.com/bviz6542/household-state-bench/tree/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/workspace_saved_navmesh_reader_source_v1)
and the [original five measurements](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/workspace_front_routes.md).
