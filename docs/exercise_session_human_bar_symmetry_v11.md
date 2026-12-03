# One fixed, grip-compatible representative of the symmetric bar-home goal

The V10 controlled reference107350006 passed the new human rotation and
translation phases, then stopped at1173ticks in lowering. Right shoulder error
55.352mm exceeded the unchanged55mm gate. More deeply, immutable bar contacts
and a body-only180-degree turn put the right hand on the opposite side of the
human shoulder frame. Reusing a deeper crouch would reduce reach pressure but
would preserve that crossed grip. Neither failed run is relabelled successful.

The fixed original CC0 bar is end-for-end symmetric. Independent decoding of its
1430vertices,2816triangles and11parts found a maximum mesh-Y-pi counterpart
residual8.27e-17m, matching triangle topology and paired materials, with no
textures. The same source asset supplies rendering and collision input. This
CPU source proof is not an independent native collision-backend, force or model
argmax verification. Mesh SHA and proof are pinned in
`barbell_storage_C2_equivalence_v11.json`.

The public task asks for the supported, released bar at its storage, without a
labelled-end direction. V11 explicitly declares the two-member physical goal
orbit for both actors. The original canonical member remains included. Robot
and SUPPLY primitives keep that member. Human RETURN binds the member requiring
the least rotation from the actual currently held bar only after facing ends,
before the first alignment command. It never chooses again during the motion.

This is an explicit NEWV11 protocol change: the actuator may use either member,
and a common final current-state orientation predicate is added for both actors
and both reference/model modes. The old terminal adapter recorded orientation
as unchecked. V11 requires minimum raw rotation-matrix error to the two members
at most2e-4Frobenius, reusing the existing V7 precise-bar endpoint bound. This is
a strengthening, not a relaxed error gate. Position/support/release/ownership,
other objects, hand/job/claim and work-completion checks remain required. If
semantic completion is reached but the native bar orientation violates this
predicate, execution stops as an unscored native backend error rather than
spending the model deadline or assigning a model semantic failure.

The source-frame operation is conjugated through the existing actual runtime
binding: `S_body = body_from_mesh * S_mesh * inverse(body_from_mesh)`. Existing
`initial_geometry.native_template_frames.barbell` records the retained operational
numeric map. Its implementation originates in a provisional bounds-consistent
candidate; the implementation's `operational_mapping_verified` label is not a
strict frame proof. FRAME_BOUND, anchor_ready and native_authority remain false;
fresh native C2 qualification is pending. No candidate is promoted to new anchor
authority. The body symmetry's translation and the home body position are exactly
unchanged. The original goal and selected goal, both candidate matrices, actual
held pose, frame, mesh hash and rotation distances are recorded separately.

The selected symmetric body direction can differ by pi from the old canonical
representative. It is not described as the old0-direction goal being reached.
The existing V10 three-phase motor then moves continuously to this prospectively
selected physical representative, preserving actual same-ID grip/contact order.
No object pose is jumped, hand exchanged, regrasp forged or attachment law
retuned. Original motor hand/shoulder/feet/head/elbow/FK/sweep/support gates, default
posture profile, source169, layout, human policy/permissions,11 model commands
and public inputs remain unchanged. The new common final orientation predicate
is the protocol addition described above. The motor still takes nominal2.4s.

CPU checks use the captured failed job to test frame conjugation, one-time
binding, continuity, hand order and unchanged contact span through303fixed path
fractions. They are not native pose/contact/foot/collision or full-task success.
The next controlled native reference must complete the human return and receive
ROOT visual confirmation of actual grip order and C2 pose before another27B
evaluation. Its result and the model result remain pending.
