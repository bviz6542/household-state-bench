# Workspace r4: explicit native Quaternion snapshot components

The r3 run completed prepare_laptop after fixed80 ENTRY/restoration and actual
work ACK. At tick140/native14s its EXIT snapshot included a robot job's native
rotation. `content()` attempted `np.asarray(Quaternion,dtype=float)`, which the
installed Magnum type does not provide. The r3 source, seed105010022, raw video
and error are preserved. This fix does not reclassify that run as complete.

Before the existing generic Magnum conversion, the snapshot serializer now
handles only the actual exported `magnum.Quaternion` type. It reads vector3 and
scalar as finite xyzw components and keeps an explicit type/component-order tag.
No normalization, quaternion sign collapse, rotation-matrix conversion, fallback,
cache-field allowance, equality tolerance or restoration check changes. Existing
copy_typed's native typed copy remains unchanged. Changed values or native types
still fail the original digest/identity/native-state comparisons.

The new r4 worker/world/profile use a fresh `workspace-useframe-v3-r4` task root
(optional prospectively pinned suffix), run kind `workspace_useframe_v3_r4_run`
and review scope `workspace_useframe_v3_r4_source`. All fixed80, original goals,
180native-second/64-choice, lease/ACK/support/reach/facing/capture/sharedOFD gates
are inherited unchanged. Old Pro roots are immutable. The one new CPU boundary
uses a facade matching the observed Quaternion export/non-array behavior; it is
not actual SDK evidence. New native/reference/Qwen results remain pending.
