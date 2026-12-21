# Bounded three-policy Qwen27B pilot

`scripts/run_family_qwen_pilot.py` is an explicit CPU controller, not an installer,
training job or endless experiment daemon. Once the reference video is good and
its independent decoded audit passes, one controller can wait for the already
running download/isolated-runtime preparations and run exactly three episodes.
No model/native process is started by importing the script or preparing its config.

The [primary run08 reference](family_native_reference.md) is now independently
validated. The [actual v4 baseline](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/family_qwen_pilot_v4_results.md) subsequently
completed three episodes and 192 model calls, with zero task successes and zero
training. A [separate v3 current-state diagnostic](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/family_native_state_diagnostic.md)
is prepared but has not run. Never restart a preserved v1–v4 output directory.

The initial three model pilots used the **v2 public-input baseline**:
`inference_protocol_v2.json` adds the static public pack-station, completed-bag
area and entrance region labels. These describe task locations, not hidden human
priority, future actions or oracle readiness. That execution froze the packaged
v2 protocol in addition to the unchanged v1 protocol (17 execution-source pins).
New executions pin 20 files including the separate v3 diagnostic and native-state helper.
The run08 reference, its saved v1 inputs and video remain unchanged.

The v1/v2 CPU watchers were stopped before any server/native child or model call;
their receipts are preserved. V3 loaded the model but stopped before evaluation
because of an exec-identity race; it was safely cleaned up and corrected in v4.
V4 is complete. Use a new declared output, condition and unused seeds for every
subsequent experiment; the diagnostic config is separate from that baseline.

Copy `configs/family_qwen_pilot_v1.example.json` to a new reviewed operator config.
The retained example filename now proposes the v2 tag/output; it is not the
historical v1 operator config or stop receipt.
Fill the actual decoded reference receipt path/SHA, original native interpreter
and paths JSON, and three genuinely unused seeds. Use a fresh output directory
and free loopback port. The example is intentionally not launchable unchanged.
The primary, suitcase-first and toiletry-first private policies run sequentially,
with at most 64 robot decisions and 500 native simulation seconds each.

Run one CPU controller on Pro6000 after checking the config:

```bash
python3 scripts/run_family_qwen_pilot.py --config /absolute/new/reviewed-pilot-config.json
```

The operator may launch this single CPU process in the background with an
exclusive new log; do not start a second controller while it is waiting. Progress
is in `controller_state.json`. The controller waits at 15-second intervals for
`DOWNLOAD_VERIFIED` and `ISOLATED_RUNTIME_CPU_IMPORT_PASS`, stops on preparation
failure/dead preparer PID and has bounded timeouts. It does not download again,
modify old environments or hold the GPU lock during preparation.

After all gates pass, it holds the shared kernel flock
`outputs/operator_records/pro6000_gpu0.lock` across one server session and all
three sequential native evaluations. Other native windows must use the same
lock. `gpu0_current_owner.json` is informational and is written only after lock
acquisition; old live owner PIDs block takeover. No other process is signalled.
Both server/native launchers also enforce the pinned Pro6000 physical GPU0 UUID.

The original download receipt is preserved. The controller checks pinned
`Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, every
original file size and config SHA, then exclusively bridges its evidence to
`model_root/download_provenance.json`. Different existing provenance is never
overwritten. The new model interpreter comes from the isolated runtime receipt;
native episodes retain the reviewed original interpreter and separate environment.

At launch, source/protocol file hashes, input receipt hashes, seeds and policy
order are frozen. Changed source stops the next episode. PID, Linux start tick,
exact argv and controller tag identify every owned child. `/health` must report
that same server/model/GPU before the first episode. After the three pilots, or
an infrastructure failure, cleanup signals only matching child processes created
by this controller, then releases the lock. Task timeout/decision-limit outcomes
are recorded and permit the next pilot; infrastructure/cleanup failure stops the
batch. Existing outputs, seeds, startup receipts and summaries are not reused.

`summary.json` reports actual task status/success, wall time, native simulation
time, HTTP inference-request wall time, WAIT choices, invalid outputs and rejected
actions. `native_and_io_wall_seconds` is total episode wall minus reported request
latency; it includes initialization, rendering and I/O, not pure simulator compute.
Three pilots are a PoC batch, not a generalization claim. There is no optimizer,
SFT or RL, and no automatic repeat after the third episode.

## Explicit existing-runtime alternative

The default remains `runtime_mode: "isolated"` and retains its original isolated
runtime checks. A separately frozen `existing_cpu_verified` config may use the
already installed `/home/users/junwoojung/hri-proactive-poc-20261126/.venv/bin/python`
after its independent CPU contract passes. This is a new v3 pilot configuration,
output and unused seeds; first stop the owned dependency-only v2 watcher without
touching its preparers or any other process. Do not launch two controllers.

Set `runtime_verification` to the actual CPU receipt with observed interpreter
identity and pin its exact `runtime_verification_sha256`. The alternative checks
the unchanged original receipt, actual `sys.executable` and `sys.prefix`, local
model config SHA/architecture, three real CPU-preprocessed image grids, all-meta
model construction, CUDA never initialized, and zero installation/download or
existing-environment changes. It preserves `.venv/bin/python` as an absolute
launch path rather than resolving the symlink into the base Conda environment.
No environment is modified or installed by selecting this mode.

The actual CPU probe passed on Torch 2.7.1+cu128 / Transformers 5.5.4. It reported
missing optional fast linear-attention/causal-convolution kernels and used the
official Torch fallback. Its diagnostic `pip check` found unrelated NumPy and
packaging constraints; that global dependency check was not claimed to pass.
CPU contract success does not establish GPU weight loading or generation: the
owned real server must still load, report the pinned model/GPU/frozen health,
and complete actual inference. The download, reference, GPU lock, source freeze,
episode bounds and owned-process cleanup gates are unchanged.

## Explicit public-mechanics control

For a new image-only information control, set `protocol_version: "v4"`,
`condition: "identity_captioned"`, `observation_assistance: "none"`. This chooses
the two global rules documented in [the public-mechanics audit](family_public_mechanics_audit.md).
The controller forwards `--protocol-version v4`, freezes both source and packaged
v4 JSON (twenty-two execution pins), and each worker snapshots the chosen version.
No current native-state assistance is appended. V4 with another condition is
rejected; default v2 image/caption and v3 native-state behavior is retained.
Use a fresh config/output/seeds only after the preceding owned batch exits; no
existing result, model request or frozen source is retroactively relabeled.
