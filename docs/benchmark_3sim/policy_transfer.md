# flat_s2_20000 policy transfer

> **Latest physical audit:** [Newton parameter validation](newton_physics_audit.md)
> now verifies mass/inertia/CoM, native mechanics and material forwarding.
> The runner defaults to native mechanical friction/damping and corrected
> caster values, with result prefix `isaaclab3_kamino_identified`. The archived
> ten-second table below predates these changes.

> Subsequent correction: [Kamino dynamics support is now verified](kamino_dynamics_support.md).
> The ten-second results below used shoulder armature **0** on Newton, so
> they remain historical diagnostics. The corrected IsaacLab3 runner defaults
> to shoulder 0.040 / wheel 0.010 and writes a separate `isaaclab3_kamino_arm004`
> result prefix. Its short application check passed; corrected ten-second
> performance has not yet been measured.

User-selected policy: `flat_s2_20000.onnx`, SHA256
`b08a3e4cecbc3cde83e4fb89b5926e2663d0738eebb5d7a5ad74628ff8084c02`.
No policy training or weight changes. This supersedes the earlier provisional
PD-only smoke as the active evaluation task.

## Completed zero-command runs (2026-12-15)

| Target | Simulated time | Safety stop | Planar drift | Peak tilt |
|---|---:|---|---:|---:|
| IsaacLab / PhysX | 10 s | none | **2.653 m** | 6.75 deg |
| IsaacLab3 / Newton Kamino | 10 s | none | **0.520 m** | 4.06 deg |
| Direct Newton Kamino (diagnostic) | 10 s | none | 0.605 m | 6.02 deg |

Both requested IsaacLab targets execute the existing policy and remain upright,
but neither meets the planned <3 cm stationary drift criterion. These runs
do not establish that one engine is intrinsically better: physical parameters
and asset geometry are not yet matched fully. The current next step is drift
diagnosis, not retraining or real-robot deployment.

CPU MuJoCo identified reference: 10 s survived, peak tilt 7.37 deg, displacement
after its 1.2 s startup 0.1002 m. Its XML asset and native friction differ, and
its reported drift window is shorter than the rows above.

![Transfer trajectories](../../artifacts/benchmark_3sim/flat_s2_transfer.png)

## Shared inference and controller

`policy_bridge.py` executes the existing SDK's `RampedPolicy` and
`ObservationHistory`, and the existing sim2sim `FlamingoActionAdapter`.
The only inference substitution is a CPU ONNXRuntime session with one thread;
SDK observations, action clipping and motor target conversion remain shared.
The worker runs in the installed `sdk` Python environment so Isaac Sim's
environment does not need ONNXRuntime or YAML installed. JSON lines carry
simulated observations and motor torques, never hardware commands.

- Raw 69-input Actor; 3 histories per observation term, in SDK order.
- Same ONNX with its fused observation normalization; no second normalizer.
- Fixed joint mapping: left/right shoulder, left/right wheel.
- Policy 50 Hz; physics/PD 200 Hz; 5 ms delay and 20 ms packet hold.
- Identified PacketPd / 4-quadrant Back-EMF; predictive shoulder guard.
- Smooth mechanical friction approximation in both target engines:
  `-friction*tanh(qd/0.1)-damping*qd` (not exact MuJoCo stiction).
- No DR for this initial zero-command transfer test; payload +3.5 kg.
- USD loop-consistent initial q_sh=-0.62, with wheel bottom 1 mm above ground.
  `prepare_policy_pose.py` solves the passive angles in USD frames. Initial
  base z=0.294069 m is the USD frame's value, not the XML's height reference.

The corrected PhysX and native Newton initial 69-observation vectors agree
within `1.79e-7`; first ONNX actions agree within `1.20e-7`.
PhysX explicitly writes default joint/root state into the simulator before
the first inference; configuring init_state alone does not perform that reset.
Between PhysX and the actual IsaacLab3 integration, initial observations agree
within `4.16e-10` and the first ONNX actions are identical. Full trajectory
agreement is not expected or claimed.

## Runners and outputs

- `play_transfer_physx.py`: IsaacLab 2.3.1 + Isaac Sim 4.5 PhysX.
- `play_transfer_isaaclab3.py`: IsaacLab3 + Newton + Kamino P-ADMM, via
  `NewtonCfg`, native actuator effort commands and an explicit clone plan.
  The integration uses Euler stepping: the installed version falls back from
  Moreau when external collision detection is selected, so Euler is explicit
  in the runner. Kamino armature equivalence is not validated.
- `play_transfer_kamino.py`: direct Newton/Kamino diagnostic, independent of
  the IsaacLab3 integration. This runner is not mislabeled as IsaacLab3.
- `plot_transfer.py`: displacement, tilt and wheel velocity from saved CSVs.

Outputs are `artifacts/benchmark_3sim/{engine}_flat_s2_20000.{csv,json,log}`
and `*_trace.json` (every policy observation and action). A safety stop uses
tilt >0.6 rad or shoulder outside [-0.77,+0.07] at each physics substep.

## Interpretation limits

This measures whether an existing policy runs and balances after transfer.
It does not establish a fair simulator ranking: USD geometry/CoM differs from
v73 XML, Kamino armature equivalence is unvalidated, and friction/contact
implementations differ. The source CPU MuJoCo run uses the v73 XML and native
mechanical friction, so it is a reference rather than a controlled ablation.
The direct Newton runner and the IsaacLab3 integration also have different
actuator/reset plumbing; report their results separately.

Surviving ten seconds is not successful stationary control. Large drift must
be diagnosed before proceeding to driving/braking comparisons or retraining.
CPU MuJoCo's console drift is measured after its 1.2 s startup; target-runner
drift covers the full ten seconds. Do not treat those windows as identical.

## Reproduce from cory

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/prepare_usd.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/prepare_policy_pose.py

source /home/cocel/IsaacSim/setup_conda_env.sh
export PYTHONPATH=/home/cocel/IsaacLab/source/isaaclab:$PYTHONPATH
/home/cocel/anaconda3/envs/env_isaaclab/bin/python lab/mj_lab/scripts/benchmark_3sim/play_transfer_physx.py --headless --fast-exit
```

In a fresh shell (without Isaac Sim 4.5 library paths):

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/play_transfer_isaaclab3.py --device cuda:0
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/play_transfer_kamino.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/plot_transfer.py
```

IsaacLab3's launcher has no `--headless` flag in this installed version;
without a visualizer the Newton runner is kitless. PhysX uses `--fast-exit`
to bypass the observed native Kit teardown hang, after saving results.
