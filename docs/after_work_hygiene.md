# After-work personal care

The person returns home and brushes teeth, washes their face, dries it and
applies moisturizer. WashFace → DryFace → Moisturize is required; BrushTeeth
is an independent block. The robot can prepare several upcoming tools or clear
finished released tools. Human self-fetch is allowed. There is no unique correct
next robot command and no forced idle to manufacture a benefit.

The six movable items are toothbrush, toothpaste, rinse cup, face cleanser,
folded face towel and moisturizer. The exact source, supply target, unused
return and acknowledged-use return map is in the task's inference protocol and
is serialized into every neutral prompt. Toothbrush supply releases directly
onto `brush_rest_home`, the region of the `brush_rest` fixture. The human may
perform that same-ID transport instead. Paste preparation starts only with the
brush physically released/reserved there and the hand empty. The person holds
paste, releases it, holds/releases the brush, then holds/releases the cup.

An unused towel returns to the clean linen home. Only an acknowledged DryFace
gesture followed by release of the same towel at `used_towel_stage` makes the
receiver its return target. Neither a timer nor moving a towel creates drying.
Use reservations, physical gripper ownership and transport claims are separate.
Supported dispenser use can finish before hand application does; this allows
early bottle cleanup without stealing an active tool.

## Implemented CPU stage

- `hygiene_workflow.py`: finite work/ownership/ACK contract, three adaptive private
  priorities, current terminal and private multi-action helpful sets.
- `hygiene_protocol.py`: full static grammar, six-item map and exactly three
  same-tick image export using generic capture/identity-label facilities. It
  does not call a model or use the family scenario's prompt/exporter.
- `hygiene_assets.py`: original CC0 brush, paste, two pump dispensers, brush
  rest, towel receiver, basin, faucet and mirror. These are rigid geometry.
  Existing boxed cleanser/moisturizer are not functional props. Existing GSO
  towel and upstream cup retain separate source/rights evidence.
- `hygiene_native_world.py`, `hygiene_gestures.py` and
  `scripts/run_hygiene_probe.py`: explicit fresh, reviewed layout or gesture
  component attempt. They initialize an empty-movable scene scaffold, author
  the declared geometry once and retain support/FK/ownership/frame evidence.

The current layout file is **DRAFT**. It deliberately cannot execute until an
independent review produces a new reviewed candidate and ROOT freezes paths,
hashes, unused seed evidence and the exact mode/phases. Logical aliases are not
geometry validation. Existing survey data showed `cabinet_39` in the kitchen and
the dresser top about 1.95 m high; the candidate instead uses the actual bathroom
bench and an accessible bedroom table for source roles. New supports/reach still
need native checks. No source scene objects are hidden or relabeled as sinks;
the new visible basin/faucet/mirror explicitly author the proposed workstation.

The probe holds the kernel `outputs/operator_records/pro6000_gpu0.lock`, checks
the Pro6000 physical GPU0 UUID and preserves seed/output exclusivity. It does
not kill other jobs or start a model. A gesture component starts with tools
explicitly staged as authoring setup, which is **not** a reference transport or
work completion. Its result never reports a household workflow as complete.

## Evidence still required

The workflow, asset/source/launch-boundary and measurement/cleanup guards have
CPU-double coverage. New frame/status/SDK checks add 17 focused CPU cases;
three hygiene-wrapper and five affected launch/grammar checks also pass.
An initial two fixture tests hit the managed Windows temporary-directory ACL;
workspace-owned fixture directories fixed that test setup issue. No native
attempt was involved. Source grammar parses as Python 3.9; that is not a native
import or compatibility proof.

The static prompt includes the complete known support-ID catalog. Bird input
labels include those fixed region identities at their actual native anchors;
they do not encode readiness, private preferences or recommended actions.
The hygiene exporter additionally excludes semantic `inside` membership fields
accepted by some other task's generic caption schema.

The probe checks the exact external dataset, scene configuration, humanoid
URDF/motion and all render/config/collision bytes before native imports. It
recomputes nonstatic hand paths from measured points, checks actual native
time deltas and numerically audits pose restoration. Actual owned Gym closure
is in a finally path even if grasp cleanup or logging fails. A final probe PASS
is written only after clean closure/evidence; none of these CPU guards is an
actual native result.

Config-relative cup render/collision paths must resolve to the exact declared
files under `hri-household-state`. The original namespace is retained as
provenance; unchanged source bytes require no new namespace alias. Pre-Env
receipts record those actual paths/hashes. They establish
declared input identity, not independent proof of GPU-loaded collision buffers.
Current support checks additionally compare the actual object's world center
with its declared region; being somewhere on the same table is insufficient.

`native_mesh_frames.py` retains every measured SDK-owned visual node and
deduplicates its body-relative matrix without skipping structural prefixes or
guessing an importer rotation. One bounds-consistent candidate is insufficient
for tool motion. `FRAME_BOUND` also requires the actual installed SDK metadata
and parent exit records, current loaded-module file/version matching, live own
`mesh_bb` empty/drawable classification, parent ownership, measured root/body
conversion and agreement of every confirmed drawable plus its aggregate bounds.
Missing API metadata stays unsupported; zero/multiple geometric matches and
contradictory drawable frames remain separate failures. Actual root/body
transforms need not be identical. The hygiene wrapper consumes markers only
after `FRAME_BOUND` and per-marker native-AABB validation. These checks support
only unchanged, unanimated, scale-one GLBs with identity source-node transforms.
No front/up/COM-zero convention supplies a mapping. The previous strict
all-node-equality prototype is preserved in the canonical build snapshot.

The new matrix/status and descriptor-exit/module checks use CPU doubles. The
actual Native3.9 preflight proved five installed descriptors exist; it did not
observe a live hygiene node, validate an anchor or authorize a gesture. New
native template measurements and independent source/plan review remain pending.
Physical contact and loaded collision-buffer identity are separate limits.

CPU/injected document and geometry evaluation is diagnostic-only: even matching
all bounds cannot create `FRAME_BOUND` or actionable markers. The production
capability binds the actual checked SDK `SceneNode`/`ManagedRigidObject` classes
and their descriptor objects, reads exact native instances through those
descriptors and rechecks their identities before use. Spoofing a Python class's
module string, constructing a records token or replaying parsed JSON is
insufficient. Saved JSON remains evidence, not an in-process motion capability.
This boundary does not claim protection against arbitrary trusted Python code
rewriting process/module memory.

Native layout, scale/import frames, reach, grasp, body/hand trajectories,
tool-tip alignment, supports and visibility remain **PENDING**. Motion uses
measured native-FK paths with actual tool IDs and explicit kinematic force-grasp
attachments, not physical tooth/skin contact. Fluids, biological cleanliness,
cloth absorption and medical efficacy are not simulated. Foot skeleton visual
bounds are not full-skinned-body contact or force validation.

The source for the complete scripted reference is now CPU-authored in
`hygiene_reference.py`, `hygiene_reference_world.py`,
`hygiene_reference_plan.py` and `scripts/run_hygiene_reference.py`. These are
separate from the preserved component source/review. They have not run in
Habitat and require a new independent full-source review. No full-reference
plan/seed has been frozen by this authoring step.

The robot can supply or return released unclaimed tools. The human can select
any currently ready work using one of three private priority variants, fetch a
missing unclaimed tool, or clear an acknowledged used tool. No policy is forced
to idle to manufacture a benefit. `BrushTeeth` remains independent while
`WashFace -> DryFace -> Moisturize` retains the agreed order. Paste, brush and
cup use one actual grasp at a time. A used towel is eligible for its receiver
only after measured drying and same-ID release at the used stage.

Transport ACKs record current native IDs, claim/grasp/release, bound-grip to EE
error, acquisition movement and actual support measurements. There is no
post-release object correction. After a robot release, its internal access
clearing follows a real navmesh path to its already declared initial position.
The operation includes **all retreat and occupied-access WAIT ticks**. This
same primitive is shared by the scripted policy variants and must be retained
for any future model policy; there is no new high-level `PARK` answer or searched
parking coordinate. Pending jobs/leases, mismatched native IDs, held objects or
incorrect current supports prevent the terminal check even after all work ACKs.

The full plan requires unchanged inspected geometry/input/source links,
actual independent all-tool/all-eight-gesture prerequisites and exact parent
exit records, current metadata/launch controls, selected installed robot and
human API source hashes, and a hash-linked local/remote unused-seed inventory.
Both actors need explicit frozen approach offsets for every region. Whole-house
camera coordinates and an observed-human-root camera-target rule must also be
explicit. No missing values are inferred. Actual navigation, transfer reach,
new standing poses and camera visibility are still checked by the future full
attempt, rather than inherited as success from a component.

Each control tick records native clock, measured tool/hand paths, bilateral foot
skeleton bounds and actual tool grasp IDs. Head/jaw/eye FK and a signed
head-to-eye-mid proxy are diagnostic only: comparing that proxy with the base
getter does not make either a unique rendered face/gaze authority. The sign is
not flipped toward a target. Visible facial alignment stays `UNKNOWN/PENDING`
until actual review; authored care gestures do not establish oral/skin contact.
The control watchdog is a resource cutoff, not a new task deadline or reward.

The recorder exports exactly three same-tick model images and the same static
mission/full action grammar, then creates a separate viewer composite. Selected
policy/future order and heuristic multi-help diagnostics stay in private audit
files. Viewer work-ACK summaries are never input images. Tick0 and every actual
tick through the attempt are retained without cuts or presentation holds;
raw files are rehashed and the entire encoded video is CPU-decoded. Cleanup
always attempts the owned Gym close and releases the GPU lock. A primary error
and partial traces remain preserved. Only current-terminal plus clean closure
and video/file checks can write the scripted-result record, and the emitted
checklist still requires independent actual review before `native_ready`.

Actual layout/frame compatibility, full transport/work execution, the uncut
native movie and model evaluation remain **PENDING**. ROOT coordinates each
later fresh GPU0 attempt after independent review. Never reuse a consumed seed
or tune a failed frozen attempt into success.
