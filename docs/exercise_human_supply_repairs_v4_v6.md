# Exercise human self-supply: actual v4–v6 coverage

The complete R28 reference supplied both props with the robot. The first 27B
pilot exposed an uncovered legal human-source route and remains **unscored**.
These new conditions start from the original evaluation init: one legal
scripted towel delivery followed by WAIT lets the unchanged human finish the
bar set, use the available towel, then fetch the missing block. No diagnostic
actor teleport or model request occurs in these checks.

| Condition | Actual stop | Meaning |
| --- | --- | --- |
| v4 / 107200003 / PID1602881 | tick338 / 33.8native s | Standing coordinate-binding error; low-reach fits0, block grasp0 |
| v5 / 107200004 / PID1614509 | tick338 / 33.8native s | Same guard, now with numeric before/after SDK measurements |
| v6 / 107200005 / PID1622720 | tick415 / 41.496native s / PASS | Same-ID low pickup, held recovery/carry, supported release and empty-hand recovery |

All environments closed, owned PIDs exited and frozen sources remained
unchanged. Failed raw results/seeds are preserved. The
[manifest](evidence/exercise_human_supply_v4_v6/manifest.json) links exact new
evidence copies, archive hashes and original PC paths. These are ROOT author
source/raw/media checks, **not independent peer audits**.

## Fixed motion and SDK connection

The low reach reuses R28 TowelWipe's smoothstep body profile: pelvis down0.30m,
head forward0.12m/down0.30m. Original source hand targets, grip, 65-iteration
solver and hand/feet/sole gates remain. Recovery happens while the measured
object remains at the actual hand; no held `pose.restore()` jump is used.

v5 found unchanged ground translation and only0.000003328m foot displacement,
but actual SDK base rotation matrix-element error0.000016451 exceeded the
existing0.00001 guard. This **matrix-element error is not metres**. The passive
formula predicted0.000000179, so translation cancellation alone did not explain
the actual readback. Exact rejected v4 matrices were not saved and are not
reconstructed retrospectively.

v6 supply-facing issues the SDK's intended full rigid Y-heading command rather
than its partial rotation setter, then uses the same ground-position setter.
It never normalizes a measured matrix, resizes anatomy/objects, moves the
admitted destination or loosens a test. v5's equivalent world-vertical
translation binding remains instrumented. Raw root/base/offset/feet/sole,
command and actual readback are recorded.

## Actual v6 gate

- Block373 grasp358, held standing recovery366, supported release407,
  empty-handed recovery415. Current destination residual0.001847m; both hands
  empty, no object claims or actor jobs;9/9 support rays accepted.
- All32 fit rows pass original hand0.065m/foot drift0.045m/sole criteria.
  Maximum hand error0.015487m and foot drift0.001122m.
- 48 held updates cover recovery/carry/facing/release; maximum grip error
  0.000001967m. Maximum observed object step0.176666m and speed1.70963m/native s
  are recorded measurements, not force-contact or velocity-limit validation.
- All101 ground-binding rows pass the same guard (maximum0.000004828).
  All27 facing commands preserve the admitted ground point.
- Whole uncut416-frame CPU decode passes; four actual grasp/recovery/release
  frames were visually reviewed. Existing camera occlusion and crowded bird
  labels remain. No all-frame visual, collision or biomechanics proof is made.

This component stops after block delivery, before BlockStretch and final
cleanup. It is not a complete new reference. Global `native_ready` stays false;
the old full reference and this additional route are distinct evidence.

After actual PASS/closed/PID-exit plus PC raw/video QA, one fresh27B development
pilot uses v6 and the original evaluation init. The coverage script is disabled.
Public input, full six-command grammar, greedy192 suffix, 48choices/240native s
and private human policy remain unchanged. No private action mask, output
repair, training, 8B run or teacher reload. Its outcome/video are reported
separately after owned closure.
