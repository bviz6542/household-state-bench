# Precise basket return motor V12

V12 changes the low-level robot solver used while the same native used towel is
held for return to the basket. It retains the original canonical body goal,
measured gripper-to-object transform K, robot base, joint limits and all existing
basket, fixture, rim, support and release checks. The three phases remain
`basket_raise_clear`, `basket_align_above` and `basket_vertical_lower`,0.8 seconds
each. The human motor, other objects, V11 bar C2 protocol and11 model commands
are unchanged. Reference and Qwen use the same V12 method.

This is an explicit new motor solver law, not just an initialization correction.
Each fit starts from the one actual current arm pose. At each DLS iteration,
axes whose proposed increments violate their original joint-step bounds are
fixed to those bounds. The remaining free axes solve the remaining residual.
The active set only adds axes, so it is not presented as a globally optimal box
QP or complete KKT optimizer. No second initial pose, fallback or failed-fit
retry is used. The80 outer iterations,0.006 finite difference,0.025 damping,
0.18 step cap, three backtracking fractions and precise0.2mm/0.0002Frobenius
acceptance remain unchanged.

The closed V11 reference actually stopped at tick1214 on the original midpoint
solver. Source-only installed-URDF FK reproduced its measured end pose within
0.356 micrometres/5.15e-7Frobenius. A current-only draft solved that one goal but
failed the unchanged declared lower-path prediction at tick1222. The separately
proposed retained-held-orientation goal also failed its one CPU qualification.
Neither was adopted, executed or used to repair a historical result. Exact draft
bytes and negative evidence are retained in the operator evidence archive.

The bound-aware law passed one sequential CPU qualification: the exact saved
1202–1214 goals followed by the fixed, originally declared1215–1225 canonical
remainder. All24 targets passed, with maximum position error8.36 micrometres and
maximum rotation error1.99e-5Frobenius; no alternate goals or seeds were tried.
This uses the pinned installed URDF in NumPy, not a Habitat execution, collision
proof, current native grasp-manager replay or support-ray verification. Native
basket release/support, whole-task terminal and Qwen execution remain pending.

The worker records the explicit V12 motor profile and step law. A future native
failure remains an unscored backend interruption; CPU feasibility is not model
success. Published old V9–V11 attempts and their consumed seeds remain unchanged.
