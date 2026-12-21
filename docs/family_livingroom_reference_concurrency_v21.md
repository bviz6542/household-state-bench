# Family reference V21: reduce avoidable scheduling waits

V21 addresses pauses observed in the completed R19 scripted family-travel
reference. It is a reference-policy and native scheduling repair, with no VLM
calls or training. **V21 completed all twelve item packs and four bag deliveries
in 275.896 native seconds.** This is one engineering reference execution, not a
VLM result or an optimal collaboration policy.

## What caused the R19 pauses

There was no rule that waited for the person to sit before dispatching the
robot. The visible correlation came from the two shared input slots: capacity
became available only after the person actually grasped a table item for packing.

| R19 native interval | Observed cause |
|---|---|
| 41.2–47.0s | Crayons and the human-carried game reserved both input slots. The next slot cleared after the person returned and grasped the crayons. |
| 61.6–80.3s | The person fetched a cleanser for a later bag while the current book was already being delivered. The book arrived at 61.6s, but the unrelated fetch delayed packing until 80.3s. |
| 93.4–110.7s | After entrance delivery, the person had no native return-to-work job. The authored policy deferred waiting-bag promotion while the robot was carrying a towel. |
| 111.9–133.0s | Just before suitcase promotion finished, the person started a long future-bag fetch despite a matching towel already being on the table. Both input slots remained occupied until packing resumed. |

The pure helper for unclaimed source items excluded partner-claimed supplies.
Treating that list as all remaining work being prepared allowed disruptive
future fetches. Moving a waiting suitcase to the active packing position was a
real slot promotion, although its unchanged flat orientation made the purpose
visually subtle.

## Narrow changes

- Distinguish unpacked, incoming and released current inputs. The person
  prioritizes current work rather than leaving for a later bag just before an
  incoming current bag or item becomes usable.
- Restrict future item preparation to the actual waiting bag. The selected
  private05 reference preference also avoids a future-bag trip while a released
  current bag still needs items.
- Allow the robot to clear a wrong item from a full input queue even when a
  matching current item is also released. Allow useful waiting-bag supplies
  while the person already owns the finished-bag delivery.
- Add an interruptible native `ReturnToWork` walk for an idle, empty-handed
  person. It creates no object/work claim or task credit, does not move an
  already seated person, and yields to newly available work. Robot dispatch
  remains independent of human seating.

The capacity remains one active bag, one waiting bag and two input positions.
Reservations still clear through actual same-ID grasp and measured origin
clearance. Packing durations, placement checks, existing motion primitives and public action
grammar are preserved. Genuine full-queue or in-flight-input waits remain;
V21 does not make a third table slot, skip time or promise an optimal schedule.

## Human promotion limitation

An intermediate attempt selected the previously unverified human waiting-bag
pickup and failed its existing standing-reach criterion. That failed attempt
is preserved. V21 retains the original private05 robot-promotion preference
instead of introducing a new full-body pickup motion in this repair. Human
promotion remains a legal enabled capability and public command; the reference
preference is not a model action mask or evidence that this physical branch
has passed. General native readiness remains false.

## Actual V21 execution

| Item | Result |
|---|---|
| Scripted reference completion | Complete, private05, fresh seed 106080003; no model calls or learning |
| Native elapsed time / full video | 275.896s / 2,760 frames at 10fps (276.0s), every control tick recorded; full decode passed, no duplicate/drop frames |
| Twelve packed items / four delivered bags | 12 unique pack commits, 4 unique finish commits and 4 actual entrance deliveries |
| Current hands, reservations and pending jobs | Empty hands, empty slots/claims and no pending jobs; same source IDs, exact memberships, four floor-supported bags and no bag-pair overlap |
| Owned environment closure / process exit | Close called without error; PID 3098535 absent; next exercise group acquired the released shared lock |
| Observed waits and return-to-work behavior | Book packed immediately on arrival; useful supply immediately after first entrance delivery; robot promoted suitcase while person was still fetching hat. The new idle `ReturnToWork` fallback was **not exercised** in this complete run. |

| Saved-log metric | R19 | V21 |
|---|---:|---:|
| Native completion seconds | 318.400 | 275.896 |
| Robot idle seconds | 82.816 | 32.400 |
| Longest robot idle seconds | 21.200 | 15.704 |
| Human idle seconds | 51.696 | 58.496 |
| Longest human idle seconds | 17.296 | 23.600 |

Overall completion was 42.504s (13.35%) shorter. Robot idle fell by 50.416s,
but human idle increased by 6.800s. Do not claim that every wait disappeared
or that both actors became continuously busy. The first 5.8s two-reservation
wait remains unchanged. The person also waits 23.6s for the last suitcase item
already in transit. A 15.704s robot wait remains during later toiletries
preparation; this reference has not been proven optimal.

At 61.8s the person starts packing the just-delivered book while the robot
starts the towel trip. After backpack release at 74.8s, the person starts
fetching the hat at 74.896s. The robot claims suitcase promotion at 91.296s
and releases it in the active slot at 95.0s while the person is still away.
These directly address the reported entrance/seating correlation. A suitcase
promotion remains a real waiting-slot-to-active-slot transport.

The result JSON is written before owned close and intentionally retains
`CURRENT_TERMINAL_PENDING_OWNED_CLOSE`; the separate original cleanup record
and completion observation establish subsequent closure. Originals were not
rewritten to manufacture a different status.

Eight decoded frames were selected at 44/62/75/92/161/181/246/275.9s.
Root and an independent assistant inspected the relevant current frames.
Static-frame QA supports concurrent activity at 75/92/161s but does not prove
continuous collision-free motion. Bird labels remain crowded and the 181s
human putdown pose is visually awkward. General native readiness stays false.

Actual run source was frozen from local commit `d61fe05` before its unchanged
patches were rebased onto newer main. Raw result, terminal, cleanup and derived
comparison records are in [the evidence directory](https://github.com/bviz6542/household-state-bench/tree/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/family_reference_concurrency_v21).
The full exported MP4 is a local research artifact, not a tracked Git asset.

Reproduce the saved-log comparison with:

```sh
python scripts/analyze_family_reference_pauses.py PATH_TO_V21_EPISODE --baseline PATH_TO_R19_EPISODE --out comparison.json
```

Idle integrates actual native-clock intervals labeled as no current job,
clipped at known task start events. Packing, transport and return walks are
active. Original R19 fixed time windows are descriptive, not matched-state
causal windows. These durations describe development executions, not a paired
VLM efficiency result or a general benchmark success rate. The two intermediate
failed engineering attempts and consumed seeds remain preserved on Pro6000.
