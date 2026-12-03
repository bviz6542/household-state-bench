# Dinner preparation-complete cleanup, opt-in V10

The dinner objective is unchanged: prepare the one five-ingredient soup, portion
two bowls, set all seven table items, and leave the used knife/board at the sink
with the existing final support, release and ownership evidence.

V8/V9 requires the final cooking stage to finish before either used preparation
tool can be cleared. This new, optional rule opens that stage once **every
required ingredient has been washed, chopped and added to the same pot**, with
no active preparation and the last knife operation released. The robot can then
clear the released knife/board while the human uses the separate ladle to stir.
The person retains the same cleanup capability when free; an active stirring
operation cannot be abandoned to force an artificial division of labour.

`DinnerWorkflow.cleanup_stage_ready()` retains the exact legacy `meal_ready`
gate. Only `DinnerPrepCleanupWorkflowV10` replaces it. The same method is used by
the real `start_transport`, current human choices and robot opportunities. The
evaluator helper filters those opportunities without reading a future policy.
All per-object held/claim/movement/source-support checks, actual same-ID grasp,
release/support ACKs and terminal predicates remain in the original bridge.
Pure FSM facts do not independently prove geometry or public observability.

The explicit reference flag is `--cleanup-readiness-profile after_all_prep_v10`.
It binds the unchanged full V8 task, `natural_v9` preparation, legacy serving and
5/4/25-second work durations. Unsupported scenarios, setup probes and old model
controllers/protocols are rejected before native imports, GPU/seed admission or
model requests. The default is `after_cooking_v8`. The existing ROOT-owned
Pro6000 GPU0 parent and whole-group kernel flock remain mandatory; this profile
does not authorize a separate run. It is included in a new execution freeze
only when explicitly selected.

The static public rule is stored in `benchmark/profiles/dinner_cleanup_v10/`
and byte-identically in the existing `data/*.json` package pattern. A future
Qwen27B trial needs its own updated public rule/protocol and prospective native
qualification. No dynamic readiness, future human choice or evaluator answer
is added to images or model input.

This is a CPU implementation candidate. The focused tests use synthetic adapter
attestations through the actual pure FSM, not Habitat. Native concurrent reach,
collision/partner clearance, complete uncut reference, exact public-input pairs
and Qwen27B results remain **PENDING**. No previous run or consumed seed is reused
as a matched V10 result, and no learning or performance improvement is claimed.
