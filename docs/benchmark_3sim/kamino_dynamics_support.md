# Kamino armature support verified — 2026-12-15

**Supported in the installed Newton 1.8.0.dev0 Kamino.** The previous Flamingo
transfer run used zero armature because the runner omitted the setting, not
because Kamino cannot simulate it.

Official versioned sources:

- [Newton 1.8 joint feature support](https://newton-physics.github.io/newton/1.8.0/solvers/index.html)
- [Kamino joint dynamics](https://newton-physics.github.io/newton/1.8.0/solvers/kamino.html)

The installed implementation reads `model.joint_armature` in
`kamino/_src/core/conversions.py` and applies it through the joint dynamics
constraints and Delassus regularization. Its internal effective inertia uses
`armature + dt * joint_damping` for effort-driven joints. This was also
checked numerically rather than inferred solely from field availability.

## GPU response tests

`verify_kamino_dynamics.py` constructs independent one-DOF worlds with body
inertia 0.010 kg m², zero gravity, no contact and explicit torque control.
Every run uses dt=0.005 s and 20 steps (0.1 s).

| Case | Expected final qd | Observed qd (rad/s) |
|---|---:|---:|
| 1 Nm, armature 0 | 10.000000 | 10.000001 |
| 1 Nm, armature 0.040 | 2.000000 | 1.999990 |
| 1 Nm, armature 0.018 | 3.571429 | 3.571418 |
| 1 Nm, armature 0.052 | 1.612903 | 1.612887 |
| armature 0.040, native damping 0.45 | 1.300794 | 1.300788 |
| armature 0.040, native friction 2 Nm, torque 1 Nm | 0 | 0.00000048 |
| armature 0.040, native friction 2 Nm, torque 3 Nm | 2.000000 | 1.999996 |

All seven cases pass the analytic check. Armature cases use
`qd = torque * duration / (body_inertia + armature)`. The damping reference
uses the implicit discrete update. Coulomb friction checks both stiction
below its threshold and motion above it.

Changing one world's armature **0.040 -> 0.052** at runtime and calling
`solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)` also
passes: expected 1.612903, observed 1.612887 rad/s after reset and reapplication
of the same torque. Other worlds retain their separate parameters.

The installed solver rejects structural changes that create/remove dynamics
rows, including an armature crossing zero when no other dynamics term keeps
the row allocated. Initialize a positive armature before solver construction.
The planned shoulder DR range 0.018..0.052 stays positive. This test verifies
an actual positive-to-positive update; it is not a completed 64-env Flamingo
DR event implementation.

## IsaacLab3 -> Flamingo -> Kamino path

`play_transfer_isaaclab3.py` now sets `IdealPDActuatorCfg.armature` explicitly:

```python
armature={".*_shoulder_joint": 0.040, ".*_wheel_joint": 0.010}
```

After importing and constructing the actual Kamino solver, the test reads
the finalized native model's named joint DOFs and asserts those values:

- left/right shoulder: `0.03999999910593033`
- left/right wheel: `0.009999999776482582`

The Flamingo integration then steps successfully for 0.005 s. This is an
application check, not a new ten-second policy-performance evaluation.
Outputs use `isaaclab3_armature_check_*` and preserve the earlier transfer
results. The runner now defaults to the corrected armature and a separate
`isaaclab3_kamino_arm004` result prefix.

## Reproduce

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/verify_kamino_dynamics.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/play_transfer_isaaclab3.py --device cuda:0 --seconds 0.005 --result-name isaaclab3_armature_check
```

Reports and logs: `artifacts/benchmark_3sim/kamino_dynamics_support.{json,log}`
and `isaaclab3_armature_check*`.

Native damping/friction support does not mean the previous transfer runner
used them: it still uses explicit smooth friction/damping. Full Flamingo
response parity, DR events and SAC++ integration remain separate work.
