# Provisional visual-bounds candidates

`native_visual_candidate_v1.evaluate_provisional_visual_candidate` is a pure CPU
diagnostic over captured JSON and exact GLB bytes. It accepts no live SDK object
or anchor argument. It never returns `FRAME_BOUND`, `anchor_ready`, native/action
authority or native readiness, even if the input JSON claims those flags.
The existing `native_mesh_frames` capability and `bound_anchor` are unchanged.

This implements the candidate-only part of the independent methods review
`bfda4d080fbd7378836d64c10fb889bac6d252d233d0fa5e4a9103dad0d4425b`.
It does not implement or authorize that review's physical-operation prerequisite.

## Accepted input scope

- The old unchanged source decoder supports static, unskinned, unmorphed GLBs
  with identity source-node transforms. Every decoded primitive point is used.
  Captured template scale must be one. Another source hierarchy needs a new
  reviewed mapper; this function does not flatten or normalize it.
- Root, body and every visual-node matrix must be finite, proper rigid
  transforms. Captured node count, identities, parent/type availability and
  root-ownership fields are required. These are captured claims, not a new live
  class-identity proof. A future caller must preserve the original collection
  and exact source/instance controls separately.
- Finite ordered xyz min/max endpoints are read without calling `is_empty`.
  The one exact saved SDK0.3.3 missing-`is_empty` error is tolerated when its
  numeric endpoints exist; other saved read errors are refused. Inverted,
  nonfinite and missing ranges are refused. Positive extent in any axis accepts
  planar and linear numeric bounds without asserting a physical surface.
- Point ranges at any coordinate remain `POINT_OR_NO_MESH_UNRESOLVED`. Their
  actual local, body, world and root coordinates are retained. They are never
  marked structural, moved to the origin, or dropped by node index.

## Candidate acceptance

The function enumerates and tolerance-deduplicates all measured root/node-to-body
matrices. It does not generate, fit, repair or rank rotations/translations.
Exactly one observed candidate must satisfy all of the following:

1. Complete positive-extent source-primitive/native-own-bound multiset coverage,
   with every multiplicity retained. A perfect bipartite assignment uses the
   fixed endpoint tolerance; aggregate fit alone is insufficient.
2. Every positive own-bound node has the same measured world matrix as the
   candidate. No positive node is silently omitted.
3. The envelope of all source primitive vertices agrees with the recorded
   root-local cumulative bound.
4. Every unresolved point lies within both the root and full-source envelopes.
   The aggregate of all positive own bounds and unresolved points also agrees
   with the root envelope.

Matrix tolerance is `1e-6`; endpoint tolerance is `0.002 m`, inherited unchanged
from the old helper. No match and multiple matches produce explicit refusals.
The returned provisional matrix is unique only within these finite measured
candidates and bounds tests. AABB symmetry, unreported drawable membership,
collision shape, semantic front/up, normal, contact and grasp affordance remain
unproved. Including unresolved points is not a conservative guarantee about
unreported geometry.

## Evidence and next stage

Seven new CPU tests cover candidate-only authority, unchanged inputs, complete
coverage/duplicates, uniform matrices, unresolved point retention/rejection,
malformed ranges/ownership/transforms, planes/lines/degenerate source points,
and refusal to rank multiple tolerance-distinct candidates. They do not import
the SDK, process a prior actual mesh result, or repeat the old frame tests.

A future native placement/grasp/transport/release attempt requires its own source
review, frozen plan, fresh seed and actual instance controls. It must measure
same-ID acquisition jump, bounded EE reach, held-relative motion, release,
current support and ownership. This CPU candidate is neither a substitute for
those outcomes nor permission to bypass any existing component/reference gate.
