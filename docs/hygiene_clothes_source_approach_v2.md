# Clothes source approach after the first complete basin stages

The closed development reference `107040013` completed face washing and hair
washing, then stopped at tick 496 (49.6 native seconds) before the robot could
fetch the folded night clothes. This is a runtime failure, with no model calls.

The existing native visibility graph was not missing. Its final goal was inside
the dry vanity's existing 25 cm expanded footprint, so no detour retaining that
goal could pass the same clearance rule. The saved clothes grip was
`[-5.8699998856, 0.7365885377, 4.9499998093]`. Applying the old offset produced
the SDK floor endpoint `[-5.5199999809, 0.1775885522, 4.3999996185]`.

Only the robot's `night_clothes_storage` approach offset changes. The new offset
is `[0.06984901428222656, 0, -0.5509433746337891]`, measured relative to that actual
grip. It reuses `[-5.8001508713, 0.1775885522, 4.3990564346]`, the same case's
successfully routed towel source endpoint. That point clears all three added
floor fixtures under the unchanged conservative test; its X margin beyond the
vanity's expanded footprint is about 5.0 cm.

The folded bundle's visual centre is not the grip. Reusing the old `+0.35 m`
offset for both items ignored this difference. The correction does not move the
bundle, shelf, vanity, person, goal or another approach. The human's clothes
approach, the single SDK projection, 4 cm floor guard, partner clearance,
same-ID grasp, FK and release/support checks are retained. No waypoint search,
native query, movement or new trial was performed to create this declaration.

The active layout now contains **six changed approach-offset cells** relative
to the original pre-navigation-v1 checkpoint: the earlier five cells and this
one additional cell. The v1 saved-map test explicitly reconstructs and checks
its historical checkpoint; the v2 test protects every other current layout
field. The two earlier standby corrections remain unchanged.

`navigation_endpoints_v2.json` links selected exact saved events and the recorded
fixture bounds. Towel pickup/release success is not copied to the clothes task.
New clothes routing, lower-shelf reach, full reference completion and Qwen
outcomes remain pending a separately frozen, fresh-seed native execution.
