# Workspace human Dock approach repair V7

The original27B V6 pilot116600000 closed UNSCORED at52.6native seconds:
human Dock placement could not satisfy the unchanged anatomical/held-frame fit.
Nineteen model responses completed. The last native action ACK was pending.
The immutable partial archive is SHA
`f3965730734c9e9bb9c4b6dc9e35e4ddcb09d316cbed6d2823401b3926d87902`.

V6's special hand-side route covered laptop, keyboard and mouse, but omitted
the human-capable Dock. The saved failed SDK body pose's required right-index1
endpoint was0.648586m from its shoulder. Actual URDF upper-arm/forearm/index1
offset lengths sum to0.577770m: that particular body pose cannot reach the
endpoint even at full extension. This does not establish impossibility of the
task or of a different approach. The CPU reconstruction uses the exact three
saved held-frame landmark pairs and original URDF, not a new native experiment.

V7 applies the same fixed hand-side approach rule to human Dock pickup/place.
There is no angular/radius/height search. The original4cm navmesh admission,
SDK solver, anatomical limits, actual grasp calibration,8mm placement landmarks,
release/support checks, body/foot/path guards, object goals/poses and18s/10s human
work remain unchanged. V6 and its previous runs are preserved.

The regression scripted reference prioritizes cable, keyboard and mouse so the
human can carry laptop and Dock, as occurred in the interrupted pilot. This is
a reference controller preference only; both actors retain every original
transport capability. Actual human Dock release AND whole current terminal are
mandatory reference coverage. The Qwen controller inherits the same V7 physical
world, original complete static six-command catalog, exact V6 public prompt,
three current images, own last8feedback, greedy192 and1native-second WAIT.
No selected human plan, evaluator answer or reference action enters model input.

Source CPU contracts pass. New native/reference/model execution remains pending
until the exact published-main plan and GPU0 ownership gates pass. A complete
reference qualifies only its actual allocation, not every possible human move.
