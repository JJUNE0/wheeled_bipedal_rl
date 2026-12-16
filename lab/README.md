# Three simulator training workspace

```text
lab/
  common/
    sacpp/                  # learner + shared checkpoint/ONNX deployment helpers
    flamingo_common/        # task, controller, physics adapters, experiment paths
    benchmark_3sim/         # shared asset preparation and evaluation helpers
  mj_lab/                   # original mjlab code, plus the common CHN4 flat task
  newton/scripts/           # Newton/Kamino diagnostics and policy transfer
  isaaclab/scripts/         # IsaacLab/PhysX diagnostics and policy transfer
  train_sacpp.py            # common training entry point
  run_sequential.py         # Newton then PhysX with saved mjlab settings
  configs/                  # checkpoint-derived training profile
  smoke_env.py              # real simulator contract checks
  status.py                 # lightweight live job status
  logs/                     # generated metrics and checkpoints (Git ignored)
```

`lab/` is a grouping directory, not a Python package called `lab`. This avoids
conflicts with the separately installed `lab.cocelo` package. Likewise the
`isaaclab/` directory does not replace the installed IsaacLab Python package.

The mjlab source directory is `lab/mj_lab/`; no root compatibility link is used.
The Python package name stays `mj_lab` so saved checkpoints can still resolve
module names. For module commands, install `pip install -e lab/mj_lab` or set
`PYTHONPATH="$PWD/lab"`. The common launcher and SAC++ training/playback
entry points add this package parent themselves. SAC++ is loaded from `lab/common/sacpp/`.
The internal `lab/mj_lab/sacpp` and benchmark helper links remain for persisted
module names and earlier helper imports.

Existing stair/Go2/TITA tasks retain their interfaces. The new common task is
named `{mjlab,newton,physx}:flamingo_chn4_flat` and trains from scratch.

## Completed runs and selected deployment policy

Newton/Kamino and PhysX finished sequentially at 30,000 vector steps each.
Their final checkpoints remain in `logs/sacpp/`; no training is running.
The existing mjlab policy is reused. The identified sim2sim search selected
`flat_s2_20000.onnx` as the best balanced policy among the tested candidates.
See [selection results](../docs/benchmark_3sim/identified_checkpoint_selection.md)
and [Newton performance diagnosis](../docs/benchmark_3sim/newton_performance.md).
Earlier concurrent 256-env runs are preserved under `logs/concurrent_preflight_*`.

`configs/mjlab_flat_s2_training.json` records the actual saved mjlab training
arguments from its 20,000-step checkpoint and SAC++ settings from the same
run's full final checkpoint, rather than inferred defaults:

- seed 42, **4096 environments, batch 16384**, 4 updates/vector step;
- gamma 0.99, n-step 5, tau 0.005, learning starts at 25;
- actor/critic learning rates 0.0003, actor 512-256-128, 5 critic heads;
- 30,000 vector steps = **122,880,000 transitions**;
- replay 2442 slots/environment = 10,002,432 transitions;
- bf16 AMP, observation/reward normalization, torch.compile reduce-overhead;
- target entropy -0.1904993788 per action dimension, evaluations/saves every 2500 steps.

Execution differences are explicit: WandB is disabled, and replay observations
use host-mapped RAM to leave GPU memory for Newton (same capacity/sampling).
Actor 69 and Critic 75 now retain the original mjlab field order, scales,
clipping, and transformations. The old mjlab physical settings predate the
CHN4 settings used here, so this still does not establish exact physics parity.
This is one seed. Source-simulator evaluations and identified sim2sim results
are recorded separately; the three-engine transfer matrix remains future work.

The three task adapters share:

- **69 Actor / 75 privileged Critic**. Actor history remains term-major,
  oldest-to-newest. Critic uses the original mjlab order: proprioception 27
  (heading drift before heading integral), terrain scan 32, wheel clearance 2,
  foot contact 2, air time 2, signed contact forces 6, caster load 4.
  Scales, clipping, force log compression, NaN handling and no Critic
  corruption match the saved `flat_s2` configuration.
- 27 common reward kernels/weights, 18 s episodes, tilt >0.6 rad and
  substep shoulder excursions outside [-0.77,+0.07] as terminations.
- 200 Hz physics/PD, 50 Hz actions; common packet delay for all four motors,
  PacketPd firmware windows and four-quadrant Back-EMF.
- CHN4 startup mass/inertia/CoM/contact/mechanical DR, episode motor gain,
  Back-EMF and 0..15 ms delay DR; sensor biases and observation corruption.
- Initial XY +/-0.5 m, yaw +/-pi, velocity +/-0.2, shoulder offsets
  [-0.06,+0.08], 6 mm initial wheel clearance; pushes every 10..15 s with
  horizontal velocity set within +/-0.35 m/s.
- Real pre-reset Actor/Critic observations for replay; timeouts bootstrap
  from their terminal state rather than the next episode's reset state.

Newton uses native mechanical friction/damping. PhysX uses the documented
smooth Coulomb approximation plus explicit damping, with native armature.
The USD geometry/CoM/inertia shape is retained; per-link masses are normalized
to v73. Native USD base height is shifted to the common 0.269 m stance
reference for task rewards, and initial physical wheel clearance is matched.
These choices do not claim exact contact/geometry parity with the XML robot.

Contact friction uses `max(robot_mu, 0)` with a shared zero-friction ground
on the IsaacLab backends, preserving the desired per-env friction sample.
This matches mjlab's robot-geom priority rule. Newton contact capacity is 64
per world, matching mjlab's configured contact allocation.

## Run and monitor

From the repository/worktree root:

```bash
# inspect exact launch commands without starting anything
python3 lab/run_sequential.py --dry-run

# launch Newton then PhysX only when their run_status files say queued
# completed runs are protected against accidental overwrite
python3 -u lab/run_sequential.py

# no simulator/GPU allocation
python3 lab/status.py
```

The runner holds a file lock, accepts only queued jobs, launches one process
at a time, and advances only after exit code 0, a complete summary, and a final
checkpoint. It halts on failure. PhysX environment setup is confined to its
child process. Completed queue log: `lab/logs/sequential_critic75.log`.

Each job writes `launch.json` with the full profile/command and
`BENCH_OUT=lab/logs/train_{backend}_seed42`. Checkpoints are in
`lab/logs/sacpp/{backend}_flamingo_chn4_flat__flat_s2_matched_critic75_v2__42/`.
Earlier `pilot_*`, `concurrent_preflight_*`, and smoke records are retained.

The installed Kit 4.5 hangs on native teardown. The PhysX standalone launcher
saves results and exits its own process directly after training; errors retain
a failing exit code. No system-wide Isaac Sim process is stopped.

## Preparation and checks

Required XML/STL assets are tracked under `assets/`; no SDK checkout is needed
for training. TITA assets now live under `assets/tita/`.

Deployment code lives in the independent
[`robot_sdk`](https://github.com/JJUNE0/robot_sdk) repository. Cross-simulator
policy transfer, PacketPd reference comparison, and legacy policy export
use that checkout:

```bash
git clone git@github.com:JJUNE0/robot_sdk.git ../robot_sdk
# Only needed when the SDK is stored somewhere else:
export WHEELED_BIPEDAL_SDK_ROOT=/absolute/path/to/robot_sdk
```

The default SDK location is `../robot_sdk`, alongside the training repository.
No submodule is required.
`select_identified.py` reads training
checkpoints locally; set `WHEELED_BIPEDAL_TRAINING_ROOT` if the original mjlab
logs are in another training checkout.

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/common/benchmark_3sim/prepare_usd.py
/home/cocel/IsaacLab3/.venv/bin/python lab/common/benchmark_3sim/fit_usd_passives.py
/home/cocel/IsaacLab3/.venv/bin/python lab/check_packet.py
/home/cocel/venvs/mjlab/bin/python lab/check_critic.py

/home/cocel/venvs/mjlab/bin/python lab/smoke_env.py --backend mjlab --dr
/home/cocel/IsaacLab3/.venv/bin/python lab/smoke_env.py --backend newton --dr
# after the PhysX environment setup above:
/home/cocel/anaconda3/envs/env_isaaclab/bin/python lab/smoke_env.py --backend physx --dr
```

All three pass 64-env finite-observation/reward and forced-timeout replay
checks. Newton/PhysX checks also exercise a forced velocity push. The batched
controller was checked against the original deployment controller over all
delay values: maximum torque difference 5.72e-6 Nm.

Newton DR readback caught a real initialization issue: explicit actuator
armature config overwrote sampled native values. The adapter now initializes
per-env native armature before solver construction and lets the actuator
inherit it. Verified 64-env shoulder values span 0.01874..0.05199 kg m².

IsaacLab 3 uses `xyzw` quaternion inputs/readback, whereas the common task
and IsaacLab 2.3 use `wxyz`. The Newton adapter converts at this boundary.
The checks assert a known 1.2 rad yaw, its heading readback, and downward
initial projected gravity in every environment. The Newton run before this
fix is invalidated and preserved under `invalid_quaternion_*`; its weights
and metrics are excluded from the current run, which restarts from scratch.

The shared SAC++ CPU deterministic-training regression test also passes
after the code migration.

Dependencies added for the shared learner: tyro 1.0.17 and its small parser
dependencies in the Newton/PhysX environments. Simulator and torch versions
were not upgraded. Original environment paths are retained.

Critic 75 restoration is checked against the saved mjlab YAML and the original
mjlab observation functions on randomized nonzero states, including clipping
and invalid sensor values: all 75 channels match exactly (max error 0).
All three 64-env simulator checks pass with 75-dimensional terminal Critic
observations. No padding is used. For this infinite flat z=0 ground, the
32 yaw-aligned ray intersections are evaluated analytically from physical
base height, and wheel clearances from actual wheel body positions, including
miss/clipping behavior. This analytical scan is specific to flat terrain.

IsaacLab's force-on-robot sign is reversed to match mjlab's robot-on-terrain
contact sensor convention; all three force components and caster upward loads
use the original transformations. Native air-time tracking is enabled at a
zero force threshold and reset with the environment; mjlab uses its original
contact-match presence counter. Contact generation remains engine dependent.
The obsolete 27-Critic run is preserved under `obsolete_critic27_*`; its weights
are not loaded into the 75-Critic learner.

## Shared code ownership

- `common/flamingo_common/experiment.py` owns the profile location, experiment
  name, Python executables, run directories and checkpoint directories. It uses
  only the Python standard library, so monitoring does not load Torch/simulators.
- `common/sacpp/sacpp/utils/deployment.py` loads the saved observation normalizer
  and deterministic actor, infers network dimensions, and exports ONNX.
  mjlab playback, Newton recording/profiling and identified checkpoint selection
  use this shared implementation. Existing `play_sacpp` imports/commands remain
  supported.
- Simulator state/physics code remains in `flamingo_common/drivers.py` and
  `vector_env.py`; task definitions remain in `spec.py`, `critic.py` and
  `kernels.py`. The cleanup does not change their computations.

Useful entry points:

| Task | Command/script |
|---|---|
| Monitor completed/current runs | `python3 lab/status.py` |
| Review sequential launch commands | `python3 lab/run_sequential.py --dry-run` |
| Start one backend | `lab/train_sacpp.py --backend mjlab/newton/physx` with its matching Python |
| Record native Newton checkpoint | Newton Python + `lab/newton/scripts/record_checkpoint.py` |
| Profile Newton rollout | Newton Python + `lab/newton/scripts/profile_env.py` |
| Export/evaluate identified candidates | `lab/common/benchmark_3sim/select_identified.py` |

Generated videos, exported policies and evaluation tables stay under
`artifacts/benchmark_3sim/`. Training logs/checkpoints stay under `lab/logs/`.
Both directories are Git ignored and are preserved during code cleanup.
