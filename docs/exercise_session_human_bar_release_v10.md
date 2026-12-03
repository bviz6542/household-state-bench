# Bilateral human bar release: rotate, translate, then lower

The closed Qwen27B run107360000 on main970904b supplied all five movable items
through actual robot grasp/release/support acknowledgements. It stopped at
1151ticks while the human returned the barbell. This is an unscored human motor
interruption; it does not establish model task success or failure.

At the failed interval, the original right hand command was0.712076m from its
commanded shoulder, versus0.577770m nominal native arm reach. The0.134306m miss
exceeded the unchanged0.055m shoulder plus0.065m hand envelope. The left hand
remained inside it. This rejection preceded another native FK fit. The preceding
interval was accepted but already used0.095744m of that envelope.

The diagnosis reconstructs the cached torso/shoulder command inputs from saved
V5 body targets and validates them against all four preceding alignment samples.
The actual fixed forward, measured bilateral body contacts and canonical body
matrices reproduce the failed original hands. They indicate a path problem:
simultaneous180-degree rotation and translation temporarily pushes the right
hand farther from its shoulder. They do not establish a global inability to
return the bar or a need to enlarge the arm/acceptance thresholds.

V10 applies the same three stages to every human bar release in reference and
model runs: rotate at the current carry XZ while reaching the original above
height, translate the canonical orientation to the original above goal, then
delegate to the original vertical lowering. Each stage is0.8native seconds;
the nominal motor takes2.4s instead of1.6s. This added0.8s counts in elapsed task
time. The original body-posture fraction/profile is continuous across stages.

The original measured left/right body contacts, canonical goals/above clearance,
assets/layout, human permissions/policy,11 valid actions, public inputs, native
fitter and held-object sweep/release/support gates remain unchanged. Human
held_update keeps its existing native keep_T recomputation from actual EE/body;
this is not the separate robot constant-K contract. V10 adds no regrasp or offset
retuning. The final lowering code is inherited unchanged.

The captured necessary-reach test checks101 fractions for each fixed stage.
Maximum sphere misses are0 for rotation,0.047447m for translation and0.098006m
for lowering, within the same0.120m necessary envelope. These CPU checks are not
native IK, foot/yaw/contact, collision, or complete task validation. The prior
robot-clearing reference did not cover this human return branch. Fresh native
reference and stock27B execution are still pending; failed seed107360000 is
preserved and will not be repeated.

The next reference uses an explicitly controlled script,
`CONTROLLED_SCRIPTED_REFERENCE_DEFER_BAR_RETURN_TO_HUMAN`. Its separate
CoverageReferenceV10 removes only `RETURN_ITEM barbell` from the robot
reference's current ordered choices. Other robot choices and the human's
original choices/fallback are unchanged. RuntimeV10 defaults, QwenV10 and the
environment retain all11 public commands and both partners' transport rights.
This script supplies branch coverage, not optimal GT or the old reference policy.

The coverage receipt requires a completed human bar return after the normal
current-state terminal, both new phase transitions, and the original final
vertical landing sample inside that return's actual attempt-to-completion tick
window. It cannot obtain coverage merely from a configured filter or an earlier
human supply action. Qwen's complete-reference gate requires this receipt's
controller label and observed coverage flag. This controlled native reference
and the later model run remain unexecuted at this CPU checkpoint.
