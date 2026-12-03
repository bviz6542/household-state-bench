# Regular held-object placement from the current arm pose

Reference107350004 on mainDD9c630 closed at823ticks /82.296native seconds,
model0. Yoga, deadlift and curl committed; squat was active. The reauthored towel
approach and same-ID375 grasp passed. The regular towel placement then failed:
position error8.05mm was within its original75mm bound, but rotation error
0.07014Frobenius exceeded0.014. The chosen midpoint-seeded branch saturated
shoulder and wrist limits. This is a motor interruption, not a Qwen result.

The actual measured K and canonical destination reproduce the saved target.
Source-only installed-URDF FK reproduces the native measured pose below1micrometre.
For the same823 target/base/limits, the original initialization reproduces the
failure, while a single actual-current-joint seed gives0.886mm /0.006396Frobenius,
within the unchanged regular gates. These are CPU results, not native release
or collision validation. The fake held-state checks in that comparison are
explicitly scoped; focused fixtures separately test the new guard behavior.

V9 applies this initialization to regular, oriented, actually held placement in
align_release. It verifies actual native ID, grasp manager, matching attachment
and unchanged K before fitting, then restores the original arm and checks K
again. It retains the original80-iteration DLS, limits, finite differences,
step/backtracking bounds, early/final thresholds and canonical target. No goal,
grasp offset, object pose, fixture or action output is repaired. There is no
multistart or selected model-specific behavior. Other phases, unheld fits and
the precise V7 bar controller remain unchanged; reference and Qwen share V9.

LayoutV8, source169, task goals, human policies/capabilities, timings and the full
static action catalog remain fixed. Known source-only alternate-order risks
remain documented and do not restrict valid model choices. Any actual motor
failure remains unscored rather than evidence that the model reasoned badly.
Whole reference, original uncut movie, current terminal/owned exit and stock27B
evaluation are still pending in this source checkpoint.
