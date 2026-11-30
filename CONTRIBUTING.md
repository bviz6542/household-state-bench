# Contributing

Use Python 3.10+ for CPU authoring. Run the tests and `hsb validate` before a
change is merged. Keep large external datasets, weights and native run outputs
out of Git; preserve per-source attribution for included assets and code.

Current task revisions belong in versioned `benchmark/scenarios/` definitions.
The corrected family workflow is separate from the pinned historical compiler.
Keep its packaged resource copy in sync and check private/public boundaries.
For the retained `benchmark/definitions/` snapshot, rebuild and compare the public
projection and full action menu. A wording or asset change must not silently add
an actor assignment, a timer, a private-state hint, or an ordering constraint.

Treat `vendor/household_state/` as immutable source provenance. Put changes in
separate adapters; record their source/version hashes. Do not update a hash to
conceal an unintended modification of imported code.

Native authoring is a separate step from CPU schema validation. Preserve failed
geometry and infrastructure attempts, use a new declared run/seed when warranted,
and never reuse a consumed evaluation seed to tune a policy. Do not label an
unrun check as passed. Use the execution host explicitly authorized by the user
and bind its physical GPU0 UUID in the frozen plan, one native/model pair at a
time. The current temporary execution host is Pro6000; the earlier NHN-only
restriction was superseded for this work. Preserve all unrelated jobs and GPUs.

See `docs/readiness.md` for the gates required before new refined-suite results.
