# Joint information control: design and completed execution

The family pilots leave two distinct information questions: whether the global
workstation/human mechanics are stated, and whether current native state is
supplied beyond the images. A small descriptive 2×2 completes that comparison:

| Input contract | Two public mechanics rules | Privileged current native facts | Status |
| --- | --- | --- | --- |
| V2 identity-captioned baseline | No | No | Completed: 192 calls, 0/3 |
| V3 `native_state_diagnostic` | No | Yes | Completed: 192 calls, 0/3 |
| V4 identity-captioned rules control | Yes | No | Completed: 192 calls, 0/3 |
| **V5 `native_state_diagnostic` joint control** | **Yes** | **Yes** | **Completed: 192 calls, 0/3; [results](family_joint_information_v1_results.md)** |

V5 clones the V3 diagnostic: same three-view/identity/region image contract,
same object fields, same privileged-current-state declaration, sixteen objects,
twenty-nine actions, bag assignments, human policies and physical mechanics.
Its neutral prompt and two global-mechanics sentences are **exactly** V4's.
Thus the added factor relative to V3 is public mechanics, while the added factor
relative to V4 is the already defined privileged current-state assistance.

The native facts may include occluded current object positions, tagged support
and actual grasp ownership. They remain explicitly **not vision-derived**.
Neither factor supplies selected/future human order, semantic bag contents,
packed counts, readiness flags, recommended recovery actions or unique GT.
The rules describe slot reservation and one-bag human work; they do not tell the
robot what to do in a particular observed state. Dynamic native facts use the
existing diagnostic provenance sidecar, not the observable-caption condition.

The new `inference_protocol_v5.json` source/packaged snapshots and
`configs/family_qwen_rules_state_diagnostic_v1.example.json` declare this cell.
The executed config used `native_state_diagnostic`, `protocol_version: v5`, the
same explicit privileged-assistance label, port 8846 and fresh seeds
104610071–104610073. Runtime binding was added only after the six-query
observation group closed and its owned controller/server exited. Existing
v2/v3/v4 defaults and protocol bytes remain unchanged. V5 is accepted only with
`native_state_diagnostic` and its explicit privileged-assistance declaration.

The loader/exporter/worker/controller now preserve the V3 privileged header,
metadata and provenance sidecar while using V5's rules. Both V5 JSON copies are
included in twenty-two source pins; actual version, argv and source snapshots
are recorded. CPU integration checks exercised the real export/request path,
the unchanged three images and 192-token action budget. The original action
server remains unchanged; the separate 512-token observation server is unused.

The bounded controller `family_qwen27b_rules_state_diagnostic_v1` actually
launched on Pro6000 GPU0 after the prior workspace owner released its kernel
lock. Its first saved inputs declare protocol v5, privileged current state,
public mechanics and no future human plan. It completed all three episodes:
192 actual responses, zero format errors and 0/3 task successes. Its first episode
packed six objects and delivered two bags; the other two packed/delivered none.
All four conditions total 768 evaluation calls and twelve decision-limit failures,
with zero training. See the [original result and cleanup evidence](family_joint_information_v1_results.md).
The owned server exited and the shared kernel lock was released. The protocol JSON's
`NOT_RUN` fields preserve its authoring snapshot. Use actual launch/results as
the execution record; do not infer task success from source support or startup.

This is a limited information-control PoC with three authored human-policy
examples per cell. The trajectories can diverge after different robot choices;
the image contract is matched, not the pixels at every decision. Fresh seeds and
the small selected scenario do not support a statistically powered factorial,
causal or generalization claim. Any later improvement under native-state text is
not a gain in visual understanding, and none of these frozen-model comparisons
demonstrates RL learning. Report actual outcomes and uncertainty separately from
the prospective design.
