# H3: current modeled wearing and camera observability

H3 is an explicit graph-bound measurement variant of the same eight-work evening-care
task. It reuses the H2 physical world, motions, public mission, static grammar,
three same-tick model images and own-feedback boundary. H2's goals and physical
motion sequence remain unchanged.
The new worker kinds and pinned private contract prevent an old H2 result from
being presented as an H3 result.

The representation remains **seven kinematic outfit segments**, with the exact
existing C2 mesh bytes. Its fit is `UNSUPPORTED`: the seams are discontinuous,
and this is not naturally fitted clothing, cloth dynamics or force/contact
validation. The H019 failure and the consumed 107040020 paused-pose diagnostic
retain their original meaning. Neither is a successful dressing/reference run.

The first actual H3 reference (seed 107040021, published main 615c3079) stopped
after six work ACKs at native tick 1366. Its visibility probe already returned
the `part` label, while the shared representation tried to add that keyword
again. This raised a Python `TypeError`; it was not a VLM result or a measured
garment-visibility failure. A subsequent shared metadata correction accepts an
already matching label, rejects mismatched labels, and copies the row without
changing the probe. Native-ID, visibility, pixel, motion and goal checks remain
in force. The failed source, seed and raw episode are preserved; this correction
does not relabel that episode as completed or authorize its repetition.

## What is preserved

The original `ChangeClothes` implementation still requires real bundle
grasp/use/release, the unchanged use duration and body-pose evidence, and the
original seven-part native-ID plus changed-RGB activation rule (four pixels,
with the same camera aggregation). H3 additionally links that actual activation
receipt to the current seven native instances. A paused geometry capture does
not substitute for the actual completed work ACK.

WashFace, ShampooHair, BrushTeeth, TowelDry, Moisturize, BlowDryHair,
ChangeClothes and Sleep remain required. Current tool supports, actual bed-rest
pose, empty native hands, work/transport jobs, claims and spatial leases remain
AND conditions. The human can still transport; multiple useful robot actions
and legitimate waiting remain possible. No training or reward change is made.

## What changes

At Sleep entry and the final state, H3 reads live registry identity/aliveness,
instance/template source identity, the original human's current root/joints and
bones, actual part transforms, owned visual nodes, node owner IDs, current
parent-chain/scene membership and nondegenerate scale/transforms. The human ID
and bone identities stay fixed; the actual pose may change normally during
Sleep. A cached activation pose is never current evidence.

Missing or unsupported getters give `UNVERIFIED`; they do not become a declared
true membership flag. Removed/replaced/off-bone/detached/zero-scale parts cannot
pass. Fresh creation attributes identify the live instance's initial template;
this is not a new GPU geometry-payload hash or an independent fit proof.

This predicate is named `MODELED_WEARING_GRAPH_BOUND`. Actual drawable-group
membership, enabled state and renderability remain separately `UNVERIFIED`.
Native graph attachment is not declared to prove these stronger properties.
Known disabled/corrupt rendering is a separate visual-integrity failure, and
that state must not be used as a VLM error. ROOT must review the fresh full
reference's actual ChangeClothes and Sleep video and pin an approval with the
segmented-representation limits before Qwen admission.

Current camera visibility is recorded separately. H3 saves the same private QA
camera renders and reports current native-ID pixel counts. It does not compare
the old standing RGB pose with the later lying pose as a clothing-change delta.
Zero current pixels have an unresolved cause unless separate evidence establishes
occlusion. A modeled-wearing PASS is never relabelled as an H2 current-pixel PASS.
Private QA and evaluator state do not enter the model images, captions or prompt.
Unobservable decision-quality labels remain unknown/unscored.

## Native API provenance and limits

The versioned [Habitat-Sim v0.3.3 wrapper source](https://raw.githubusercontent.com/facebookresearch/habitat-sim/v0.3.3/src/esp/bindings/PhysicsObjectBindings.cpp)
defines object identity/aliveness and owned visual-node readbacks. The
[SceneNode reference](https://aihabitat.org/docs/habitat-sim/habitat_sim.scene.SceneNode.html)
documents scene/parent/scaling/transformation/owner access, but is current
documentation rather than proof that every installed 0.3.3 getter works.
The collector reads actual properties and blocks on unavailable evidence. It
does not invent a renderer-enabled API, hide the original avatar, change a node
transform or create a render proxy.

The two preserved class-documentation attempts were stopped by strict optional
CPU dependency import guards (`torch`, then `pynvml`). Those are documentation
observation failures, not simulation/seed failures or evidence of missing APIs.
No further query or renderer experiment is started by this implementation.

## Version, package and execution boundaries

The author/private contract is
`benchmark/scenarios/after_work_hygiene_v3/wearing_state_contract.json`; its
packaged copy must be byte-identical. This directory describes an opt-in
measurement variant, not a replacement public household flow. The H3 validator
requires both contract copies and all H3 sources in the frozen source closure.
Qwen requires an actual complete closed H3 reference with the same physical
setup and measurement source, plus the separately pinned visual review.
A successful process exit alone is insufficient. If all work is complete but
current graph evidence is unavailable, the result is unscored/unverified rather
than a scored model failure.
Legacy `native_v2_*` files remain inherited physical-bridge evidence; H3 terminal
records explicitly carry `measurement_variant`, activation and current-state
fields rather than a fabricated `current_worn_visual_verified=True`.

The current model controls retain H2's maximum 64 calls. A possible 1024-call
full-horizon study is a **separate, unfrozen protocol proposal**, not implemented
or selected here. No seed is reserved. CPU doubles and source review cannot
qualify installed native getters, a complete reference, natural cloth fit or a
Qwen result. Native qualification remains pending.
