# Deadlift endpoint-consistent elbow targets (V6)

V5's actual native run fixed the torso parent-chain problem, but an independently
specified source-relative upper-arm hint disagreed with the forearm and original
hand target. One recorded elbow residual exceeded the unchanged 80 mm gate.

V6 changes only the elbow postural target for the original deadlift source. It
retains V5 body targets, original hand/bar paths, the 169 source samples, solver,
weights, and all actual FK acceptance gates. The old source upper-arm direction
selects a bend plane rather than an independent elbow position.

Within nominal reach, the new elbow target satisfies both native arm lengths.
Beyond nominal maximum reach it is a fully extended native upper-arm soft hint,
with original hands unchanged. A hand target beyond the existing shoulder plus
hand error envelope is rejected. Unsupported near-folded targets are rejected.
At the straight-arm limit the plane is irrelevant and the upper-arm target is
explicitly straight. A nonstraight pose with no source bend-plane direction is
also rejected rather than choosing a hidden alternate pose.

CPU tests use the preserved motion04 anatomy and original 505-frame source file;
they do not certify actual native FK, grasp/contact, full rendered continuity,
or the later V5 run's initial anatomy. Generic exercises retain V5. The intended
next integration selects V6 only for DeadliftSet, including its neutral setup
calls. At this checkpoint the runtime factory and human-work guard still use
V5; V6 is an unwired CPU candidate with native qualification pending.
