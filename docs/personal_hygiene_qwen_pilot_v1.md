# One Qwen27B hygiene development pilot

The first actual model command was `SUPPLY_ITEM toothpaste`, a valid action on
the complete thirteen-command public interface. The native executor stopped
before the robot grasp because its four fixed FK starts failed. This pilot is
**UNSCORED_RUNTIME_INTERRUPTION**. It does not establish a VLM task failure,
success rate, or collaboration-time result.

The pilot reused the exact H22 task sources, objects, poses, human preference,
camera/public-input contract and D6000 budget. It used fresh seed107030000,
64model choices at most and192suffix tokens per call. Only one call actually
occurred. The pinned Qwen/Qwen3.8-27B ran greedy BF16 inference with thinking
disabled, no adapter/training, action mask, output repair or retry. Its input
was the same-tick bird/human/robot triplet, static public mission/grammar and
own past feedback; this first call had no feedback. No private future or GT
was supplied. The reference is an existing demonstration, not a new matched
seed comparison.

| Actual native time | Observed behavior |
| --- | --- |
|0.000s|Qwen returned exactly `SUPPLY_ITEM toothpaste`; valid grammar, six suffix IDs including EOS. Robot claimed toothpaste378; human independently claimed toothbrush377.|
|1.800s|Human received the actual same-ID toothbrush grasp ACK. No robot grasp ACK occurred.|
|2.400s|Robot reached the declared oral-source approach and attempted toothpaste grip FK. Four starts exhausted; its initial arm was restored and execution stopped.|

The four best recorded endpoint errors were0.61218/0.40524/0.35768/0.48510m,
against the unchanged0.025m tolerance. The grip target was
`[-11.66574955,0.44165969,-8.15175915]`; native support checks had confirmed
toothpaste378 at its declared source. The normal action was accepted before
the motor error. No work stage completed, and there is no evidence here about
next-tool preparation, used-tool recovery, WAIT quality or later transitions.

H22's successful scripted division assigned toothpaste supply and return to the
human. Its robot transported the toothbrush, towel and moisturizer; robot
toothpaste supply was not exercised. Thus one completed reference did not
validate all public robot branches. A valid alternative model choice exposed
an executor coverage gap.

The full actual pilot contains25consecutive frames,2.5presentation seconds and
2.4measured native seconds. All parent/model/native PIDs exited and the owned
environment closed without cleanup errors. The original video and all outcomes
are preserved. A separate full-length sharing copy corrects an inherited viewer
title suffix only; all25frame times remain identical. The incorrect suffix was
not part of any model input.

Archive0a959b629821cd56bce2845b441bb22a03a317079da1ef0d55306122888e6adc
contains123files/11,297,090bytes; PC CRC, every manifest SHA and full video decode
passed. Evidence is in
`benchmark/evidence/personal_hygiene_qwen_pilot_v1/`. The checks link saved raw
inputs, outputs, ACKs, FK records and process exit; they do not independently
recompute model forward/argmax or native FK. The short stopped duration must not
be compared to H22's successful133.4seconds as a speed improvement.

## Narrow executor repair candidate

CPU-only analysis found a nearby verified native joint configuration in H22's
robot toothbrush pickup. Rigidly transferring its saved actual EE point to the
failed approach predicts2.82cm error, still above2.5cm and not new native FK
evidence. It suggests a different starting basin may help; it does not prove
geometric reachability or the exact cause of every failed start.

A quarantined candidate would use that declared configuration as one numerical
seed for toothpaste source pickup, retaining four starts,70updates per start,
joint limits, target, tolerance, paused fitting, failure restoration and eight
executed reach intervals. Other default starts remain unchanged when no hint
is supplied. Four new CPU boundary checks passed. No object, goal, role, public
action or model output is changed. The candidate is not deployed or native
verified. Its proposed next check is one fresh-seed literal toothpaste-supply
prefix with the ordinary adaptive human scheduler, actual same-ID grasp,
transport and supported release, after the shared GPU owner approves the next
window. No further model/native execution was automatically started.
