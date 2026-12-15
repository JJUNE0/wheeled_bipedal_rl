# Three simulator training workspace

```text
lab/
  common/
    sacpp/                  # one SAC++ learner implementation
    flamingo_common/        # task spec, reward kernels, batched PacketPd, physics adapters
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

Compatibility links preserve existing commands and checkpoint module names:

- repository `mj_lab -> lab/mj_lab`
- `lab/mj_lab/sacpp -> ../common/sacpp`
- `lab/mj_lab/scripts/benchmark_3sim -> ../../common/benchmark_3sim`
- old shared diagnostic filenames link to their backend-specific scripts.

Existing stair/Go2/TITA tasks retain their interfaces. The new common task is
named `{mjlab,newton,physx}:flamingo_chn4_flat` and trains from scratch.

## Current run: Newton first, reuse completed mjlab

The completed mjlab policy `flat_s2_20000.onnx` is reused. No mjlab retraining
is running. Newton runs alone on the GPU; PhysX waits for Newton to finish
successfully. The earlier concurrent 256-env jobs were stopped and preserved
under `lab/logs/concurrent_preflight_*`; their timings are excluded.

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
The old mjlab Critic has 75 dimensions; the new flat adapter has 27. The old
mjlab physical settings also predate the CHN4 settings used here. Matching
learner hyperparameters does not establish an otherwise identical benchmark.
This is a first seed, and convergence has yet to be evaluated.

The three task adapters share:

- **69 Actor / 27 privileged Critic**, with the Actor retaining the existing
  deployment contract and term-major, oldest-to-newest three-frame history.
  The flat Critic is base linear velocity (3) + Actor terms without history
  or corruption (23) + privileged heading drift (1). Terrain-only Critic
  features are omitted for this flat benchmark on all engines. Original
  tasks and their 71/75-dimensional Critics remain unchanged.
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

# launch queued Newton then PhysX (already launched; do not run a second copy)
python3 -u lab/run_sequential.py

# no simulator/GPU allocation
python3 lab/status.py
```

The runner holds a file lock, accepts only queued jobs, launches one process
at a time, and advances only after exit code 0, a complete summary, and a final
checkpoint. It halts on failure. PhysX environment setup is confined to its
child process. Current queue log: `lab/logs/sequential.log`.

Each job writes `launch.json` with the full profile/command and
`BENCH_OUT=lab/logs/train_{backend}_seed42`. Checkpoints are in
`lab/logs/sacpp/{backend}_flamingo_chn4_flat__flat_s2_matched_v1__42/`.
Earlier `pilot_*`, `concurrent_preflight_*`, and smoke records are retained.

The installed Kit 4.5 hangs on native teardown. The PhysX standalone launcher
saves results and exits its own process directly after training; errors retain
a failing exit code. No system-wide Isaac Sim process is stopped.

## Preparation and checks

The worktree lacks some untracked STL meshes. The mjlab launcher uses the
installed source asset directory through `FLAMINGO_ASSET_DIR` if needed. Its
v73 XML SHA256 was checked equal to the worktree's XML. The original checkout
is read-only throughout this work.

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/common/benchmark_3sim/prepare_usd.py
/home/cocel/IsaacLab3/.venv/bin/python lab/common/benchmark_3sim/fit_usd_passives.py
/home/cocel/IsaacLab3/.venv/bin/python lab/check_packet.py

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
