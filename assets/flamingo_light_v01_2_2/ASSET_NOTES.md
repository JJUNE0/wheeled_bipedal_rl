# Flamingo Light v01_2_2 cosim profile

MuJoCo model of the robot trained by the alternating-feet stair task (`Isaac-Velocity-Rough-Flamingo-Light-Stair-Step-*`)
of Isaac-RL-Two-wheel-Legged-Bot. Generated, not hand-written:

```bash
python tools/build_flamingo_light_v01_2_2.py \
  ../lab/flamingo/assets/data/Robots/Flamingo/flamingo_light_v01_2_2/flamingo_light_v01_2_1_merge_joints.usd \
  envs/flamingo_light_v01_2_2/assets
```

The builder needs `pxr` (usd-core) and `trimesh`; the generated XML and STL files do not.

## What comes from the training USD

- Body frames from the USD rest pose; hinge axes from the joint frames. Forward kinematics at `qpos = 0` matches every
  USD body pose to 1e-8 m.
- Mass, centre of mass, principal inertia and axes of all 13 links (`UsdPhysics.MassAPI`).
- Collisions as PhysX builds them: the authored wheel cylinders (r 0.076 m, 0.046 m wide, 15 mm outboard of the joint),
  convex hulls of every other link's collision mesh.
- The four-bar loop: `left/right_lower_joint` (excluded from the PhysX articulation) become `connect` constraints at the
  same anchors; the loop is closed exactly at rest.
- Visual meshes (the 695k-face base in four parts under MuJoCo's face limit).

Not modelled: the caster drives (kp 100 N m/rad toward 0, casters never touch the ground in normal use), PhysX contact and
rest offsets, PhysX's patch friction (MuJoCo uses condim 4 with 0.02 torsional friction, as `flamingo_light_v03_0_1`).

The model keeps the CAD's small left/right differences: leg links 0.197 / 0.184 kg with different centres of mass and
meshes, the left upper-link pivot 0.9 mm further out, a 0.8 mm loop gap on the left. They are in the training asset too.

## Evaluation tool: `tools/eval_stair_step_v01_2_2.py`

Runs the Isaac evaluation protocol (`scripts/co_rl/eval_stair_step.py`) headless on CPU workers: the training's stair
tiles (exact per-tile riser and tread from the terrain generator's seed), 0.35 m/s command, the training's actuator model
(PD per 5 ms physics step, per-group 0-4 step lag), randomisation and termination terms.

Checked against Isaac with `tools/check_obs_replay_v01_2_2.py` (Isaac states replayed into MuJoCo, 200 control steps):
the 124-dim policy input agrees to 5e-6 (scan included) and the numpy actor reproduces Isaac's actions to 1e-7.
In a fixed-base open-loop step the shoulder responses are broadly similar (the 60-point reference comparison has
0.025 rad shoulder RMSE and 1.68 rad/s wheel-speed RMSE). The approximately -0.06 rad shoulder holding error also
occurs in MuJoCo: at target -0.6 rad it settles near -0.662 rad. A fixed-root gravity/potential-energy check confirms
this is gravity-induced PD tracking error, not an Isaac-only offset. Do not infer a -0.06 rad transfer correction
from the older v03 `SHOULDER_OFFSET` experiment.

## CoSim-reference policy repair (2026-10-31)

The original model_2749 remains at 0 %. Its actor was adapted directly in MuJoCo while keeping this robot asset,
the evaluator's dynamics, observations, action application and pass/fail rules unchanged. On a new seed (3), 256
trials per row, the adapted actor reaches >=1 riser in 77.3 / 76.6 / 60.5 / 69.9 % on rows 0 / 3 / 6 / 9.
The 15 cm >=3-riser rate is only 12.1 %, so this is not a whole-course stability guarantee.

The release actor is `flamingo_light/cosim_eval/repair_2749/release/actor_2749_cosim_repaired.npz`.
See the [repair report](../../../../cosim_eval/repair_2749/REPAIR_REPORT.ko.md) for paired trials, independent actual
tread-support checks, before/after videos, limitations and reproduction commands. The reusable adaptation tool is
`tools/finetune_stair_step_mujoco.py`; no inference adapter or oracle geometry is required by the released actor.

## Result (2026-10-30, two-stage stage 2 model_4999, 256 trials per row)

| row (riser) | Isaac (H200, 256 env) | MuJoCo (this profile) |
|---|---|---|
| 0 (9.3 cm) | 90.2 % | 0.0 % |
| 3 (11.3 cm) | 90.2 % | 0.0 % |
| 6 (13.3 cm) | 89.1 % | 0.0 % |
| 9 (15 cm) | 76.6 % | 0.0 % |

The approach matches Isaac for the first 0.8 s (base height within 1 cm, pitch within 0.05 rad), then MuJoCo runs faster
(1.1 vs 0.8-0.95 m/s at the riser) and rolls more (-0.3 vs -0.1 rad, the left shoulder held 0.1 rad less extended), and
at the first riser the body pitches past 0.6 rad or hits the stairs. None of these changed the 0 %: stiffer joint limit
and loop constraints, 5 substeps, contact solref 0.005-0.01, friction 0.5 or 0.8, a -0.06 / -0.1 rad shoulder offset,
a 0.1-0.2 m/s command, a 0.3 rad pre-skewed spawn, switching every randomisation off, or a 1.2 rad tilt limit.

## Independent re-audit (2026-10-31, model_2749)

Detailed results, scripts, hashes, traces and experimental limitations are in
[the model_2749 report](../../../../cosim_eval/debug_2749/REPORT.ko.md).

Fresh Isaac evaluation (64 environments per row, 10 s, command 0.35 m/s) gives 98.4 / 96.9 / 98.4 / 92.2 % on rows
0 / 3 / 6 / 9. Fresh MuJoCo evaluation (256 trials per row, 15 s) gives 0 % on all four rows. Independent actual
terrain-mesh/vertical-force checks confirm sustained simultaneous elevated wheel support in Isaac in 31/32 row-0
and 27/32 row-9 trials. These counts use a stricter success definition than the original detector.

USD-to-MuJoCo masses, COMs, inertia tensors, joint axes, collision hull support and wheel dimensions agree to numerical
precision; the physical tensors were also compared with the actual PhysX runtime, not only authored USD. Moving-state
wheel positions agree to a few micrometres. No gross geometry/mass/axis conversion error was found.

The dedicated evaluator is an approximation of the Isaac protocol. Confirmed discrepancies include missing caster
drives, reconstructed left loop anchor (0.8 mm axial difference), final-sample absolute contact-force sums instead of
signed body-net contact history, initial delay-buffer fill, stale wheel-geom transforms after integration, mass
randomisation without matching inertia scaling, static/dynamic and per-shape friction differences, and `--no_random`
using friction 0.65 whereas the nominal PhysX robot actually uses 1.0. Targeted diagnostic variants correct these
settings individually or in stated combinations; none demonstrates successful transfer. See the report for exactly
which combinations and sample sizes were tested.

The same model reproduces Isaac actions from recorded inputs within 1.83e-7. One scan ray at an edge in the fresh
300-step trace differs by one riser because of micrometre-scale global-coordinate rounding; the other 21,599 cells
agree within 1e-5 m. This is a boundary case, not a general observation-layout mismatch.

Imposing the same state and replaying the same actions still produces different dynamics after one 20 ms control
step. Matching nominal friction and caster drives does not remove this difference. Initial contact-free intervals
also differ, so contact alone has not been isolated as the cause; loop constraints, integration and free-base dynamics
remain relevant. The defensible conclusion is actual Isaac climbing plus failed MuJoCo transfer, with an unclosed
dynamics gap. These tests do not establish which simulator is closer to the real robot.
