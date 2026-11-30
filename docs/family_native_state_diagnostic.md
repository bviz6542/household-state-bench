# Current-state diagnostic after the first Qwen pilot

**The corrected diagnostic v2 completed 192 actual model calls and 0/3 tasks.**
See the [separate result and limitations](family_native_state_diagnostic_v2_results.md).
The image-based pilot completed 192 calls and 0/3 tasks.
This next condition tests whether clearer current state helps recover from the
observed incompatible input queues. It is a **privileged diagnostic**, not a
visual-caption baseline, learned policy, reward improvement or generalization result.

The public prompt still omitted the two-slot reservation and one-bag-at-a-time
mechanics. A separately versioned [public-mechanics control](family_public_mechanics_audit.md)
addresses that information confound; current-state assistance alone does not.

Use the separately named `native_state_diagnostic` condition in public protocol
v3. V1 and v2 files, the completed v4 pilot, its raw requests and videos remain
unchanged. V3 retains the v2 neutral mission, 29-action grammar, three images,
identity/region overlays and execution-feedback window. It additionally gives
the current object positions, current native work/ready-table support relation
and actual gripper ownership. These native facts can include occluded objects;
the prompt and sample provenance explicitly say so.

`family_observable_state.py` reads only native objects, current grasp managers
and current support predicates. It does not read human policy, active bag,
input-slot ledger, future order, bag membership, packed counts, evaluator
readiness flags or an action recommendation. Below-world representations are
omitted without listing their hidden IDs, count or reason. The complete static
action grammar remains available; no hidden-state action mask is added.

The declared configuration is
`configs/family_qwen_state_diagnostic_v2.example.json`: same checkpoint and actual
GPU-tested runtime, same three authored human policies, 64 choices / 500 native
seconds, fresh seeds 104610051–104610053, separate output
`outputs/family_qwen27b_state_diagnostic_v2`. The controller pins 20 execution/input
files, including the new helper and both v3 protocol copies. No optimizer is used.

Launch only on Pro6000 GPU0 through the common controller/lock after other owned
GPU groups have released it. Do not adopt a running model server or change an
active evaluation's source. A successful diagnostic would motivate studying
visual/current-human-state grounding; failure with this assistance would keep
planning, recovery and feedback memory as possibilities. Neither outcome alone
proves that a specific reasoning capability is present or absent.

Compare actual task status, WAIT/rejection traces and recovery actions with the
saved v4 pilot. Inspect initial raw-image/layout hashes for correspondence;
fresh seeds and three examples do not establish a statistical effect. Report
privileged assistance separately in every result table and retain the original
image-only outcomes. This document is not a result receipt.

The [v1 infrastructure attempt](evidence/family_state_diagnostic_v1_infrastructure/summary.json)
stopped before inference, with **zero model calls**, because the native adapter passed an
unrecognized assistance-provenance field to the strict sample exporter. Its
source, seed104610041, model startup and owned cleanup are preserved; the other
two planned seeds were not launched. This is not a diagnostic task failure.
The corrected adapter keeps the provenance whitelist unchanged and writes
`native_state_provenance.json` separately after successful input export and
before HTTP inference. Three CPU integration tests exercise the real V3 exporter,
native-world double and request builder together, including continued rejection
of unknown provenance. V2 is a separate run with fresh seeds; no failed output
directory or input sample is overwritten.
