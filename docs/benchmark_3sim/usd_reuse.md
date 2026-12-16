# Existing USD reuse — 2026-12-15

Use the existing `flamingo_light_v03_0_2_merge_joints.usd` through a generated
override layer. The source archive is never edited. XML-to-USD conversion is
not required for this path.

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/prepare_usd.py
/home/cocel/IsaacLab3/.venv/bin/python lab/mj_lab/scripts/benchmark_3sim/check_newton_import.py
```

Outputs (ignored by Git):

- `artifacts/benchmark_3sim/flamingo_light_chn4.usda`: reference this in the environment.
- `artifacts/benchmark_3sim/source/`: original layered USD and geometry; keep with the override.
- `artifacts/benchmark_3sim/asset_audit.json`: input hashes, per-body values, checks and differences.

The script checks the composed asset after reopening it from disk:

- 13 rigid bodies matched to XML, including alias `FR_caster_link -> FR_cater_link`.
- Masses set per link from v73: total `5.23067555 kg` instead of `4.94905236 kg`.
- Principal inertia scaled by each body's new/old mass ratio. Source local CoM
  and principal axes are retained because USD and XML body frames differ.
- Shoulder limits set to `[-inf, +inf]`. The controller must enforce
  `[-0.77, +0.07] rad` through the shoulder guard and substep termination.
- Existing angular drives have zero stiffness and damping, including passive
  joints. Motor effort budgets remain 35 Nm (shoulder) / 17 Nm (wheel), since
  Newton imports maxForce as its external torque limit; passive budgets are 0.
  A custom external torque actuator is required;
  the prepared asset alone has no position/velocity controller.
- Both `left_lower_joint` and `right_lower_joint` still connect valid bodies
  and retain `excludeFromArticulation=True`. These are existing revolute loop
  closure joints; they are not newly generated spherical joints.
- Collision schemas are moved from Xform groups to their descendant meshes
  in the override layer (source instances are made editable in that layer).
  The unmodified archive imports **zero** collision shapes into Newton. Mesh
  geometry is retained and the source `convexHull` approximation is preserved.

## DR integration contract

The prepared asset has **no payload** baked in. At runtime add `+3.5 kg` to
`base_link` for identified evaluation (`8.73067555 kg` total), or sample
`+2.5..+4.8 kg` for training. Apply payload exactly once. Sample all DR from
immutable prepared defaults, never from the previous episode's randomized
values. Follow the common mass-dependent inertia scaling when adding payload.
Native actuator drives must remain disabled when installing PacketPd.

DR does not make different nominal models identical. This reuse path accepts
the source geometry and retains differences in CoM, inertia shape, joint
frames and collision representation. In particular, the old USD's caster and
shoulder anchors differ from v73 and its wheel collider uses a mesh rather
than the XML's analytic cylinder. Equal mass distributions alone do not
establish physical parity. The report records local anchor differences;
these are diagnostics, not a common-frame kinematic error metric.

## Validation boundary

For subsequent dynamic smoke results and remaining contact issues, see
[smoke_results.md](smoke_results.md).

Asset composition checks pass. Newton import also passes with **13 bodies,
15 joints (including the floating root and both closure joints), 13 collision
shapes**, and total mass `5.23067555 kg`. Before the collision-schema override,
the same import produced zero shapes. This does not establish PhysX/Kamino dynamic
stability, contact sensor compatibility, base height, or response parity.
The `0.269 m` spawn/height target must be rechecked with this geometry before
training. Run a short engine smoke test and Phase 1 open-loop tests before
reporting a controlled physics benchmark. No training or hardware deployment
is performed by this preparation script.
