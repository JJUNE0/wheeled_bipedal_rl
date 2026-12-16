# Newton/Kamino physical parameter audit — 2026-12-15

The installed Newton/Kamino applies the tested inertial, mechanical and
contact parameters. This audit checks both **actual solver buffers** and
**physical response**, rather than only Python configuration objects.

## Actual Flamingo through IsaacLab3

`audit_newton_robot.py` checks the finalized Newton model and Kamino's
internal model. The integration runs the selected `flat_s2_20000` policy for
0.1 s after the audit, using the corrected native mechanical settings.

| Property | Expected / verified value | Verification |
|---|---|---|
| Total mass with payload | 8.7306757 kg | per-link USD -> Newton -> Kamino |
| Inertia | USD principal tensor rotated into each body frame, payload-scaled | all 13 bodies; includes off-diagonal elements |
| CoM | retained USD local CoM | all 13 bodies -> internal Kamino CoM |
| Shoulder armature | 0.040 kg m² | both shoulder DOFs and internal Kamino `a_j` |
| Wheel armature | 0.010 kg m² | both wheel DOFs and internal Kamino `a_j` |
| Shoulder mechanical damping | 0.45 Nm s/rad | native `joint_damping` and Kamino `b_j` |
| Shoulder dry friction | 2.0 Nm | native `joint_friction` and Kamino `f_j` |
| Wheel mechanical damping | 0.042 Nm s/rad | native buffers |
| Wheel dry friction | 0.15 Nm | native buffers |
| Caster armature/damping | 0.001 / 0.001 | all four passive caster joints; XML defaults |
| Contact friction | 0.9 | all 14 shapes (13 robot meshes + ground) |
| Contact gap | 0.001 m | all 14 shapes |
| Gravity and timestep | [0,0,-9.81] m/s² / 0.005 s | model and backend solver step |

Inertia/CoM verification is against the **reused USD**, not a claim that its
geometry/inertial shape equals v73 XML. Per-link masses are normalized to v73;
the USD CoM, principal axes and inertia shape remain as documented previously.

### Corrections made

The old runner applied `-friction*tanh(qd/0.1)-damping*qd` outside the solver.
It now defaults to `--mechanics native`, initializing native friction and
mechanical damping **before solver construction**, and removes the external
approximation in that mode. No double application is made. The old path
remains selectable with `--mechanics explicit` for historical reproduction.

The old USD-derived caster joint values were zero after disabling its drive
springs. The native path now sets their passive armature and damping to the
v73 XML defaults, both 0.001.

Native motor PD gains remain zero because external PacketPd computes motor
torques. Mechanical damping is a separate field from actuator derivative gain.
The engine effort budget is deliberately 1000 Nm, while motor torque is limited
in PacketPd to 35/17 Nm before being sent to the engine. This separates motor
effort from passive friction/damping reactions. The shoulder has no native hard
stop; the target guard and substep termination enforce [-0.77,+0.07] rad.

## Physical response checks

### Mass, inertia, CoM and 64 distinct worlds

`verify_newton_inertial.py` runs zero-gravity, no-contact analytic fixtures:

- Same 1 N force: mass 1 kg gives 0.100000 m/s after 0.1 s; 2 kg gives
  0.050000 m/s.
- Same 1 Nm torque: inertia 0.010 gives 10.000000 rad/s; inertia 0.020 gives
  5.000000 rad/s.
- A 0.1 m CoM offset on a 2 kg rotor changes the inertia about the pivot from
  0.010 to 0.030. Expected 3.33333 rad/s; observed 3.32968 rad/s (0.11% error).
- 64 worlds simultaneously use different positive masses/inertias, CoM
  offsets, armatures 0.018..0.052, friction 0.3..3.5 and damping 0.10..0.80.
  **All 64 analytic response checks pass**; maximum relative error is 0.063%.

The 64-world buffer statistics are saved in `newton_inertial_support.json`.
They prove per-world physical parameters work in the solver. They are not a
completed 64-Flamingo training environment or its startup/reset DR events.

### Ground friction

`verify_newton_contact.py` pushes a settled 1 kg box with 8 N for 0.2 s:

| Both surfaces' friction | Expected vx | Observed vx |
|---|---:|---:|
| 0.4 | 0.8152 m/s | 0.815199 m/s |
| 0.9 | 0 | approximately 0 |
| 1.3 | 0 | approximately 0 |

This verifies tangential friction affects the contact solution, not only a
stored material number. Shapes need unique labels across the heterogeneous
fixture worlds; otherwise the installed material registry rejects duplicate
names with different coefficients.

### PacketPd controller (actual shared deployment code)

`verify_packetpd_values.py` passes 12 checks against the SDK/sim2sim code used
by the Newton runner:

- shoulder kp=81.5, kd=1.12; wheel kd=0.84; limits 35/17 Nm;
- Back-EMF slope=1.65 and all four speed/torque quadrants;
- firmware target windows using 90/1.5/36 and wheel 1.5/17;
- 5 ms delay and 20 ms held-packet timing;
- motor stall saturation at 35 Nm under the high-kp DR case.

Controller timing/gains/Back-EMF are intentionally implemented in software.
They are not misreported as nonzero Newton native PD gains. The delay queue
and the same `FlamingoActionAdapter.compute_packet` are used by the actual
policy worker.

## Remaining scope

These checks do not establish identical trajectories/contact numerics across
engines, nor replace a full Flamingo DR implementation. Native mechanical
values, armature and caster settings have changed since the earlier 10 s
transfer plot; the old 0.52 m drift result must not be attributed to this
corrected configuration. A new ten-second policy evaluation is separate work.

The [Newton 1.8 Kamino documentation](https://newton-physics.github.io/newton/1.8.0/solvers/kamino.html)
describes the solver's per-DOF joint dynamics. The measured evidence here
comes from the installed implementation and saved test outputs.

## Reproduce from cory

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/verify_kamino_dynamics.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/verify_newton_inertial.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/verify_newton_contact.py
/home/cocel/anaconda3/envs/sdk/bin/python lab/mj_lab/scripts/benchmark_3sim/verify_packetpd_values.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/play_transfer_isaaclab3.py --device cuda:0 --seconds 0.1 --result-name newton_full_physics_check
```

Reports/logs live under `artifacts/benchmark_3sim/`: `newton_inertial_support`,
`newton_contact_support`, `packetpd_support`, and
`newton_full_physics_check_physics_audit.json`. The last runner checks 74
buffer/value conditions and then steps the complete robot with the policy.
