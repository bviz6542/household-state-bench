# Dinner run06: fixed whole-task bird selection did not pass

This was one **setup-only engineering run**, not a task episode or model
evaluation. Pro6000 physical GPU0, fresh seed `104620009`, PID `3828052`, output
`outputs/dinner_v4_camera_selection_run06`. No model calls or training occurred.
The actual setup completed, its owned environment closed, the PID was absent
and the shared GPU0 kernel lock was available afterward. Other jobs were not
signalled. The selected private policy was not executed: the event list is empty.

The only prospective change was `--bird-camera fixed_public_v1`. Before the
first recorded frame, the optional selector rendered its predeclared 48 eyes
(eight azimuths × two distances × three heights). It used the seven public
station anchors, all eight transformed corners of the one actual dining
receptacle, and the public same-pot contents plane. It read no workflow
readiness, task progress or future human order, and asserted that camera
selection did not advance native world time. Human/robot views, actors, object
placements, food appearance and work durations were unchanged.

**Zero candidates passed. The original bird camera was retained.**

| Geometric rejection | Candidates failing |
| --- | ---: |
| Seven station anchors inside padded frame | 0 |
| Whole dining receptacle inside padded frame | 1 |
| Pot contents plane inside padded frame | 0 |
| Contents plane minimum span ≥24 pixels | 48 |
| All nine native content rays clear | 48 |

The largest recorded minimum contents-plane span was **23.3280839265 pixels**.
The 24-pixel value is an authored engineering threshold, not a validated
readability measure. Native rays recorded stage and furniture blockers. Only
the same pot's native ID was excluded, because its convex collision proxy
fills the authored open bowl; stage, hood and actors were not excluded. A
collision-ray rejection is not by itself a pixel-level segmentation finding.
No threshold was lowered and no blocker was ignored to force selection.

The setup result is separate from [run05's full reference and raw cue
review](dinner_raw_cue_run05_observation.md). Run05 passed ten terminal checks
but its three raw views did not expose a readable cooking transition. Run06
does not fix that observation failure and did not run the full-task audit.
Dinner model readiness therefore remains false, with model/training counts zero.

The next camera condition should be a **permanent fixed stove close-up**,
selected only from public setup geometry inside the room. Its raw source must
be stored separately. If added as an inset to the bird image, the experiment
has three model images but **four native camera sources**: preserve both actual
camera matrices, source hashes, fixed panel/resize transforms and the separate
composite hash. Never call a composite raw bird, attach one camera matrix to
both panels, turn the inset on only at readiness, follow the pot after delivery,
or add a READY/progress caption. Both source pixels and final model-resolution
pixels require pre/post cue review before a fair cooking-completion evaluation.

Dinner engineering runs now total nine: two setups, five full references with
the same primary human policy, and two intentional 25-second camera probes.
The 48 setup camera candidates are not 48 task trials or human strategies.

Original records are in [the run06 evidence directory](evidence/dinner_camera_selection_run06/SHA256_MANIFEST.json).
All eight original file byte lengths and SHA256 values were checked after
transfer. The viewer PNG remains external; metadata is preserved in Git.

- Selection audit SHA256: `279056e330faacc59bd86a28666b6f62d5710e8001611cb5a5b879a64b065f6f`
- Execution freeze SHA256: `f95e196f9c4b9ea3439805172673d47ac9d0720735c00618e9284d23f3544c25`
- Owned cleanup SHA256: `a068fff572bc52d0d7e622f7438c155fae0d3ed52264e2c1aa678391fa2f1288`
