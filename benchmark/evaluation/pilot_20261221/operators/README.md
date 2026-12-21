# Pilot operator sources

These are experiment-specific components. CPU rescoring does not import or
launch them. Full execution needs the original versioned scene, simulator,
model access, condition plans and operator records. There is no automatic
download of data or weights.

- [Kimi generation guard](../../../../scripts/kimi_guard_v2.py) parses the static
  public menu and recent feedback. The Kimi serving and comparison scripts
  under `scripts/` use the December retry policy. The v1 names refer to the
  underlying comparison drivers. For the native launcher, supply `HSB_ROOT`,
  `HSB_NATIVE_PYTHON` and the pinned `HSB_GPU0_UUID` instead of host-specific
  paths or device identifiers. Use the original GPU 0 ownership protocol.
- [Family controller](family_takeover.py) is opt-in. Before running a V21 trial,
  call `install(trial)` then `install_reach_margin(trial)`. These rules act
  only after the robot budget and require a genuine human transport.
- [Dinner](dinner.patch) and [workspace](workspace.patch) are independent
  native source overlays for the repaired Kimi conditions. They preserve
  the shared baseline. Check each patch from a fresh checkout using
  `git apply --check benchmark/evaluation/pilot_20261221/operators/dinner.patch`
  or the corresponding workspace file. The dinner overlay addresses plate
  approach, table placement and final heading. The workspace overlay
  changes the arm fit for the dock and cable. Neither bypasses release checks.
- [Astra](astra/) contains the public loopback packet client and specialized
  dinner and hygiene adapters. CLI variants expect an authorized local
  executable via `HSB_CODEX_CLI` and a running simulator bridge. Controllers
  can issue real inference calls. Keep generated packets and sessions local.

The repository contains source adaptations for inspection, including portable
environment-variable bindings. It does not bundle frozen operator environments.
