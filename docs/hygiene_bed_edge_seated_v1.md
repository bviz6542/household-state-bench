# Optional bed-edge seated rest goal

The user changed the end goal after the preserved H3 case25 attempt:
the person should finish personal care and **sit resting at the bed edge**.
Lying down, head-on-mattress placement and physiological sleep are not required
by this new goal. Select it explicitly with
`bed_rest_profile: "bed_edge_seated_v1"`. Omitting that field preserves the
historical lying-bed motion/criterion. Old failures and consumed seeds are not
renamed as successes of this new version.

The seven preceding works, real props, routes, tool ownership, clothing
activation and H3 current modeled-wearing predicate remain. The internal work
ID `Sleep` and its legacy phase ID `sleep` are compatibility identifiers; the
profile's public mission, motion result and work ACK explicitly mean seated
rest, not lying down or biological sleep.

One seated candidate comes from the same measured mattress and declared bed
entry. It uses the existing lower-body native FK fitter. This profile skips
arm IK and does not require either hand to hit a precise packing target;
both native hands must still be empty. Existing natural rest-arm joints are
retained. No alternate seat, root-height search, layout change or second
candidate is introduced.

The body criterion uses actual left/right hip and knee observations: knee
angles 55–135 degrees, knees at least 0.20 m forward of the hips and hip–knee
height differences below 0.20 m. Native/URDF foot visual bounds must be
available and stay above floor minus 0.003 m. The actual pelvis must be within
0.045 m per coordinate of the declared bed-edge seat plus the existing 0.10 m
pelvis offset. A fresh ray below the pelvis must identify the actual bed
within the existing 0.40 m support gap. These are authored kinematic criteria,
not verified skin/cloth contact or a force simulation.

The existing native joint/root interpolation executes the single sitting
waypoint, followed by at least three strictly advancing measured rest
samples. There is no recline waypoint. Head and feet are allowed off the
mattress; their old lying-pose enclosure is not applied. The current terminal
rereads the seated body and bed support and retains all empty-gripper, current
prop/support, job/claim/lease and H3 current garment-state requirements.
Root must separately inspect the actual video before model admission.

The already computed full endpoint audit is saved privately before accepting
or rejecting the candidate. A failed body fit remains unsupported and the
existing finally block restores the input pose. Merely arriving standing,
waiting, a diagnostic write or a historical work flag cannot complete rest.

Six new CPU contracts passed once with fake native bindings. They cover the
new free-hand seated goal, standing/foot/pelvis/support/ownership negatives,
measured time, one candidate/no recline, audit failure/restore, and the
unchanged legacy packing-hand gate. These tests do not establish native
feasibility, a complete reference or a Qwen result. New native verification
and the matching stock Qwen27B run remain pending.

The shared seated helper keeps its old `fit_hands=True` default. Its source
bytes nevertheless changed, so the historical Family32 reference cannot
qualify a run from this new main tree. Exact old bytes belong only in that
historical CPU fixture; the production source guard remains strict and a
fresh latest-source Family qualification remains pending.

The preserved case26 attempt measured knees at 146.55/142.42 degrees while
the shared fitter anchored the ankles to the floor below this high mattress.
The new explicit seated profile instead uses each actual measured thigh/shin
length: a horizontal thigh and vertical lower leg, allowing dangling feet.
It faces the outward normal of the same declared entry-side edge; seat,
mattress, entry and all body/support thresholds stay unchanged. This mode
does not apply a root-floor height correction. The Family/default floor-foot
policy is retained. Four new target contracts passed; actual native fit and
Root video review are still pending, and case26 is not relabeled or retried.
