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
action or model output is changed. The subsequent authorized check is described
below; it did not complete the delivery and no second model pilot was started.

## Authorized repaired delivery-prefix check

The isolated executor is version23/source d030a20. A first launch stopped in file
validation before Environment creation because the isolated directory lacked
its runtime-path file. It made no FK, motor or model calls; the attempted group
and reserved seed107030001 are preserved. A separate path-corrected plan binds
the exact existing H22 dependency files and copies the existing asset payloads.
Both case templates passed the actual Native3.9 file/eleven-asset validation
without loading Habitat, Torch or an Environment. No tool geometry, grip,
approach coordinate, tolerance or numerical seed changed during this recovery.

One actual model-free literal prefix then ran with fresh seed107030003:

| Native time | Actual evidence |
| --- | --- |
|1.800s|Human grasped original toothbrush377.|
|2.400s|Declared seed0 passed the original toothpaste grip target with0.00033619m point error, below0.025m.|
|3.200s|Robot grasped original toothpaste378 with its actual same-ID ACK.|
|About4s onward|Both actors waited for occupied actor access. Two detour calls per actor produced no usable route.|
|15.696s|The unchanged120stationary-tick guard stopped execution. Both tools remained held; no robot release ACK occurred.|

The human brush-rest and robot toothpaste-preparation destinations projected to
the same native floor approach point. The saved route attempts and occupied
footprints establish blocking in this trace. They do not prove unavoidable
geometry or fully explain the coupled humanoid pose/footprint behavior.

The pickup repair therefore has one positive native grasp result, while the
delivery prefix remains unsupported. This is a model-free executor diagnostic,
not a Qwen success/failure or a full reference. It made no output or role mask.
The conditional Qwen case107030004 was explicitly NOT_ATTEMPTED and its seed
was not reserved. No extra retry or numerical/layout search followed.

The owned parent/native processes exited and the Environment closed. All158
consecutive video frames,15.8presentation seconds, were preserved and CPU
decoded. Archive32b6e2665aa09a48c53c7ec69ab9fa804c5b346f034ad701cb5622110c2f6ccc
contains121files/9,856,627bytes with PC CRC/all-manifest-SHA PASS. The raw video
is8742d50962b38de3c80f45f96fd06d95e6cf739ff411b7fa9ee252514919a181.
Small original receipts and analysis are in
`benchmark/evidence/personal_hygiene_executor_repair_v23/`. Global native/model
readiness remains false. Further shared-access recovery would be a new executor
change requiring its own declared check, not a VLM performance improvement.

## Subsequent V24 development episode

The later authorized physical-access executor and its model-free handoff check
enabled one fresh full Qwen27B episode. It reached the current terminal at367.8
native seconds, after64model responses and human cleanup. Repeated supplies,
six format rejections and zero robot return commands remain visible in the full
movie. This does not relabel either earlier failed attempt or establish an
efficiency gain. See [the V24 evidence and observation limits](personal_hygiene_access_v24.md).
