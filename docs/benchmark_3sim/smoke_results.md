# USD dynamic smoke — 2026-12-15

The reused USD runs in both **IsaacLab 2.3.1 / Isaac Sim 4.5 PhysX** and
**Newton 1.8 / Kamino** on the RTX 4090. This is a single-environment asset
smoke, not full Phase 0 or Phase 1 physical parity.

Each run uses dt=0.005 s, 200 steps (1 s), payload +3.5 kg (8.73068 kg total),
initial shoulder q=0 and a 0.5 s ramp to -0.62 rad. Provisional external torque
PD uses shoulder kp=81.5, kd=1.12, 4-Q limit 35 Nm / slope 1.65; wheel kd=0.84
and effort limit 17 Nm. Packet hold, delay, shoulder guard, armature and
mechanical friction are **not yet implemented** in these smoke runners.
Fixed-base runs keep the root at z=0.35 m. Floating-base runs start there and
fall onto a ground plane; they have no learned balance controller.

| Run | Maximum loop anchor separation | Result |
|---|---:|---|
| PhysX fixed | 0.020 mm | finite motion, loop maintained |
| PhysX floating | 0.493 mm | finite motion, loop maintained; tips onto base |
| Kamino fixed | 0.102 mm | finite motion, loop maintained |
| Kamino floating | 0.633 mm | finite motion, loop maintained |

The provisional loop smoke threshold is 2 mm. It is distinct from the plan's
2 mm **base height** tolerance. No base-height or balance pass is claimed.
The floating poses depend on the transient drop and controller; they cannot
establish the correct nominal base height. Final PhysX height was 0.128 m on
the local mesh ground; an earlier stock Grid ground run gave 0.238 m. Kamino
gave 0.248 m. These are diagnostics, not matched initial-state parity results.

## Issues found and addressed

- Source USD has CollisionAPI on Xform groups. Newton imported 0 shapes.
  The generated layer puts collision schemas on 13 mesh colliders.
- Setting every drive maxForce to zero also sets Newton's external torque
  budget to zero. Keep stiffness/damping zero but retain motor maxForce
  35/17 Nm. The fixed-base shoulder now holds about -0.645 rad under gravity
  in both engines (gravity compensation is not part of this simple PD).
- Explicit robot/robot collision filtering is applied in the Newton smoke.
- PhysX contact sensors initialize successfully, including `FR_cater_link`.
- Raw conda Python does not expose IsaacLab or Isaac Sim without the runtime
  environment setup below. No environment packages were installed/changed.
- Kit 4.5 hangs during native shutdown on this workstation. The standalone
  PhysX runner offers `--fast-exit` to explicitly skip teardown after writing
  results, preserving a failing exit code and recording this separately in
  `physx_*_shutdown.json`. Earlier completed runs needed process termination
  after results were written; a Python timer could not interrupt native cleanup.

## Remaining before declaring parity

Kamino reports ground contacts on leg/wheel meshes in the fixed-base case
where PhysX reports none. Inspect collider transforms, contact gap/margins
and convex hull geometry before interpreting contact or height differences.
Then initialize a common, loop-consistent q=-0.62 pose without a drop/ramp,
measure wheel/caster clearance, and repeat with the complete PacketPd model.
The current smoke establishes that the asset can move without loop breakage;
it does not establish matching contact behavior or policy-ready dynamics.

## Reproduce from the cory worktree

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/prepare_usd.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/check_newton_import.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/smoke_kamino.py --fixed-base
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/smoke_kamino.py

source /home/cocel/IsaacSim/setup_conda_env.sh
export PYTHONPATH=/home/cocel/IsaacLab/source/isaaclab:$PYTHONPATH
/home/cocel/anaconda3/envs/env_isaaclab/bin/python lab/mj_lab/scripts/benchmark_3sim/smoke_physx.py --headless --fast-exit --fixed-base
/home/cocel/anaconda3/envs/env_isaaclab/bin/python lab/mj_lab/scripts/benchmark_3sim/smoke_physx.py --headless --fast-exit
```

CSV trajectories, JSON summaries and logs are in `artifacts/benchmark_3sim/`.
Generated assets are ignored by Git; archive + script recreate them. No RL
training, real robot deployment, or remote push was performed.
