# Workspace human Dock approach repair V7

## V7b superseding narrow repair

V7 reference116710000 stopped at40.464native seconds before Dock pickup:
applying the new side approach to the previously qualified source was a
regression (right EE error95.34mm; two pinch landmarks37.24/56.77mm).
That actual run and its source/seed remain immutable. V7b retains V6's actually
qualified legacy Dock source approach and changes ONLY the held Dock's
destination approach. No target, height, anatomical tolerance or support rule
changes. The new reference directly tests real motor execution, actual human Dock
release and the full original current terminal. It does not call the standalone
V6 paused component helper: peer review found that helper retains diagnostic
events/cache and does not enclose all setup in its restore transaction. That
helper and its historical runs are unchanged. Original Qwen inputs and
capabilities remain unchanged.

The text below records the initial V7 proposal; its pickup change is superseded.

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
