# Hygiene static route admission and motor parity

This backend revision shares the existing **static** path-acquisition branch
between current physical-access admission and actual navigation. It changes no
task goal, work order, tool, layout, canonical approach or standby point.
All eight work stages, including Sleep, retain their original current-state
requirements. The H3 garment predicate is unchanged.

Previously admission checked the raw navmesh shortest path against added
fixtures. The motor could instead use its existing bounded fixed-fixture
detour. Admission could therefore reject a path that the static motor branch
could plan, and incorrectly ask an idle partner to yield. The old short-path
admission branch also omitted fixture occupancy. These are source-level
inconsistencies. The missing failing polyline and per-cause checks in case22
mean neither is established as that episode's actual failure cause.

`plan_static_nav_route` performs the same native shortest-path query and, when
needed, calls the unchanged `static_fixture_route`. Its original corner
candidates, 0.25 m fixture inflation, 0.06 m corner margin, 0.04 m snap bound and
34-node cap remain. No actor-detour planning is added at admission. The motor's
dynamic actor avoidance, timing, candidate limits and per-step checks remain
unchanged. This is static planner parity, not complete route-feasibility parity.

The requested body start and canonical goal use the native `Vector3` type.
Case23 exposed an exact-start-Y boundary error in the first version: the native
floor path began 2.9802322387695312e-08 m below the actual body base, with exact
XZ and goal. The current floor-boundary revision uses the existing
`connected_floor_approach` API for one read-only current-island start-floor
query. The floor must have exactly the body's XZ and the same walking island;
Case24 then showed the second actual SDK branch: a nonzero route began exactly
at the requested body base instead. The raw route must begin at exactly one of
those two measured representations (body or its verified current-island floor)
and end at the exact canonical goal. The private assessment records which
representation was returned; an unrelated third start is rejected.
The selected motor/clearance polyline remains `[actual body base] + raw[1:]`,
as in the old motor. No body pose, goal, standby, numeric tolerance or alternate
route candidate is changed. Nonfinite, unsupported or horizontally shifted
floor representations fail closed. The actual failed case and seed remain
preserved; this new CPU boundary check is not another native run or proof of
case22's cause.

`route_geometry` uses the existing actor `segment_clear` and fixture
`path_clear` predicates as an AND. The 0.45 m actor radius and the predicates'
boundary conventions remain. A valid start-equals-goal singleton still checks
both occupancies; an empty route does not pass. Fixture indices are logged when
the existing boxes provide no names. Geometry is never edited to make a route
pass.

Admission and clearance record fresh, private typed assessments. A navmesh or
static-fixture rejection is not attributed to an actor and cannot initiate an
idle-partner yield. Actual actor blockage can use only the original declared
standby. If the actor is already exactly there and the route remains blocked,
the attempt stops without a fake clear ACK. FIFO, approach-zone owners,
non-preemption of active care, claim ordering, same-ID ownership and persistent
terminal bed-rest semantics remain.

The new diagnostics are marked `not_model_input`; they do not enter the static
mission, images or own-feedback input boundary. A planning result is never
cached as unconditional passage authority. Admission and motor may run at
different current states, and runtime collision checks remain active.

The author ran ten new CPU tests once with fake pathfinding, real shared route
functions, the existing bounded fixture helper and a real robot-navigation
generator driven by a fake clock. Two older spatial tests only update their
test-double seam from boolean to typed assessment; their assertions remain.
They were not rerun by the author. Existing route helpers were AST-compared,
and the dynamic motor tail was compared after newline normalization.
The floor-boundary revision adds four focused CPU tests, including the saved
coordinate delta and the real robot-nav generator with a fake clock. Its small
successor updates those four to include both observed case23/case24 branches
and a truly unsupported third Y. Only these changed four are run once; the
prior ten and full suite are not repeated by the author. Actual native
qualification of this two-representation boundary remains pending.

This explicit callgraph and those measured test fields are not a universal SDK
mutation trap, actual native route replay, whole reference, model result or
performance improvement. Case21 and case22, their source checkouts and consumed
seeds remain immutable. Main integration, independent review and a separately
planned fresh native reference are still required before any Qwen admission.
