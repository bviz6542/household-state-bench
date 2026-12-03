# Canonical bar release from the current native arm pose

The full reference on main `08f9d6d`, seed107350002, closed at634ticks /
63.4native seconds with zero model calls. It passed all169 original deadlift
source samples0..504, yoga, and an actual curl pause/release/regrasp/resume.
It did not finish the remaining exercises, recovery and cleanup. This is a
runtime interruption in a scripted reference, not a Qwen failure.

The V6 supply and return lane executed. At the storage endpoint, the original
Cartesian release procedure began rotating the held bar toward its unchanged
canonical goal. Targets631..633 passed precise position/orientation checks.
At634, the solver restarted six finite-limit joints at their midpoints,2.708rad
from the actual current joint vector. Its selected branch saturated two wrist
limits and stalled at46.657mm position error /0.645062Frobenius rotation error.
The634 target was1.558mm and34.308degrees from633. These records show failure of
that bounded solve; they do not prove that every permitted joint configuration
is unable to reach the target. The failed interval was not committed as a bar
movement. The original raw files and consumed seed are preserved.

V7 changes only initialization of the precise held-bar alignment/lowering solve:
the actual current finite, in-limit joint vector is the single starting point.
It retains the canonical six-dimensional goal,80iterations, damping, finite
differences, step/backtracking bounds, joint limits,0.2mm /0.0002Frobenius final
gates and restoration on exit. It uses no alternate goal, symmetric-pose
substitution, multistart or relaxed threshold. Regular/nonbar solves retain
their original implementation. Reference and Qwen use the same motor class.

The original measured attachment, same native ID, full2.2m bar sweep, V6 lane,
layoutV7, WorldV4, source169, human policies, public inputs and task deadline
remain unchanged. Source-only URDF arithmetic is a CPU diagnosis; it cannot
certify new native release/contact behavior. A complete current reference,
original uncut movie, current terminal and owned-exit evidence are still
required before stock27B evaluation. No new full reference or model outcome is
claimed by this source checkpoint.
