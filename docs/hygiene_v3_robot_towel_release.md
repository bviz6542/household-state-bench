# Robot towel release repair

The frozen H3 Astra attempt on 16 December 2026 stopped at native tick1235 while
placing face_towel at used_towel_receiver. Its bounded native FK fit constrained
three tool-frame points, fixing both position and the initial towel orientation.
The failed four starts and consumed seed117050001 remain archived.

The optional motor profile `hygiene_v3_robot_towel_bottom_center_v1` changes only
the robot's final used-towel placement objective. It fits the measured native
world AABB bottom center to the same receiver anchor with free orientation and
a5mm fit tolerance, retains the existing four fixed starts and70iterations, and
shows the same eight interpolated native arm ticks. The existing same-ID release,
empty-hand, parent-support, complete interior bounds and bottom-support checks
remain required. There is no object pose assignment, post-release correction,
relaxed success predicate or additional public action. Other transports and the
unspecified legacy profile keep their previous behavior.

A GPU0-only paused component reconstruction of the actual failed grasp/base/arm
state reproduced the old orientation-constrained failure. The free-orientation
fit reached3.62mm error; release passed the unchanged inside/bottom support
checks with empty hands and no object pose correction. This was a component
probe at native time0, not an episode, reference completion or model result.
Its evidence is under the external operator record
`h3_towel_paused_component_s117050002`.

The H3 plan and reference qualification must explicitly share this motor profile
and include its source in the pinned closure. Under this profile, the scripted
reference tries robot towel cleanup after supply, so it exercises the repaired
primitive before a new pretrained evaluation. This scripted preference is not
forwarded to the VLM and does not alter the simulated human policy.

Native full-reference and Astra results require separate actual run receipts.
Old Qwen/Kimi and interrupted Astra results must retain their original executor
version; a completed new Astra episode alone would not establish a strictly
matched model ranking.
