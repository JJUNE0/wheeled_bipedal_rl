"""Single-world Kamino asset smoke test; provisional PD, not PacketPd parity."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import argparse
import csv
import json
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverKamino

from prepare_usd import REPO


def rotate(q, v):
    return v + 2 * np.cross(q[:3], np.cross(q[:3], v) + q[3] * v)


def run(args):
    wp.set_device(args.device)
    robot = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(robot)
    robot.add_usd(str(args.usd), floating=not args.fixed_base,
                  xform=wp.transform((0, 0, 0.35), wp.quat_identity()),
                  enable_self_collisions=False, load_visual_shapes=False)
    # Explicitly exclude every robot/robot pair for this asset-only smoke.
    for a in range(robot.shape_count):
        for b in range(a):
            robot.add_shape_collision_filter_pair(a, b)
    base = next(i for i, n in enumerate(robot.body_label) if n.endswith('/base_link'))
    old_mass = robot.body_mass[base]
    robot.body_mass[base] += 3.5
    robot.body_inertia[base] *= robot.body_mass[base] / old_mass
    robot.add_ground_plane()
    builder = newton.ModelBuilder()
    builder.add_world(robot)
    model = builder.finalize()
    model.rigid_contact_max = 256
    cfg = SolverKamino.Config.from_model(model)
    cfg.use_fk_solver = False  # default authored pose is already loop-consistent
    cfg.use_collision_detector = False
    solver = SolverKamino(model, cfg)
    state, output = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    solver.reset(state, config=SolverKamino.ResetConfig.preserve())
    solver.reset(output, config=SolverKamino.ResetConfig.preserve())
    control = model.control()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    labels = model.joint_label
    qs, vs = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    sh = [i for i, n in enumerate(labels) if n.endswith(('left_shoulder_joint', 'right_shoulder_joint'))]
    wh = [i for i, n in enumerate(labels) if n.endswith(('left_wheel_joint', 'right_wheel_joint'))]
    loops = [i for i, n in enumerate(labels) if n.endswith(('left_lower_joint', 'right_lower_joint'))]
    parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
    xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
    shape_bodies = model.shape_body.numpy()
    rows, contact_bodies, contact_pairs = [], set(), set()
    for step in range(round(args.seconds / 0.005)):
        q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
        # Ramp from authored q=0 to -0.62. A floating wheel robot may tip without
        # a balance policy; balance is not an asset pass/fail criterion here.
        target = -0.62 * min((step + 1) * 0.005 / 0.5, 1)
        force = np.zeros(model.joint_dof_count, dtype=np.float32)
        for j in sh:
            vel = qd[vs[j]]
            pd = 81.5 * (target - q[qs[j]]) - 1.12 * vel
            force[vs[j]] = np.clip(pd, -max(0, 35 - 1.65 * max(-vel, 0)), max(0, 35 - 1.65 * max(vel, 0)))
        for j in wh:
            force[vs[j]] = np.clip(-0.84 * qd[vs[j]], -17, 17)
        control.joint_f.assign(force)
        state.clear_forces()
        pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        aa, bb = contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count]
        contact_pairs.update((model.shape_label[a], model.shape_label[b]) for a,b in zip(aa,bb))
        for shapes in (contacts.rigid_contact_shape0, contacts.rigid_contact_shape1):
            for idx in shapes.numpy()[:count]:
                body = shape_bodies[idx]
                if body >= 0:
                    contact_bodies.add(model.body_label[body])
        solver.step(state, output, control, contacts, 0.005)
        state, output = output, state
        poses = state.body_q.numpy()
        if not np.isfinite(poses).all():
            raise RuntimeError(f'Nonfinite body state at step {step}')
        errors = []
        for j in loops:
            a, b = poses[parents[j]], poses[children[j]]
            errors.append(float(np.linalg.norm(a[:3] + rotate(a[3:], xp[j, :3]) - b[:3] - rotate(b[3:], xc[j, :3]))))
        q = state.joint_q.numpy()
        rows.append(dict(time=(step + 1)*0.005, base_z=float(poses[base, 2]),
                         left_sh=float(q[qs[sh[0]]]), right_sh=float(q[qs[sh[1]]]),
                         loop_error_m=max(errors), contacts=count))
    args.output.mkdir(parents=True, exist_ok=True)
    mode = 'fixed' if args.fixed_base else 'floating'
    with (args.output / f'kamino_{mode}.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(mode=mode, seconds=args.seconds, dt=0.005, steps=len(rows),
                   mass=sum(model.body_mass.numpy()).item(),
                   max_loop_error_m=max(r['loop_error_m'] for r in rows),
                   max_contacts=max(r['contacts'] for r in rows),
                   contact_bodies=sorted(contact_bodies), final=rows[-1],
                   contact_pairs=sorted(contact_pairs),
                   scope='asset smoke only: ramped provisional PD; no PacketPd, delay, friction or armature parity')
    summary['loop_gate_pass'] = summary['max_loop_error_m'] < 0.002
    (args.output / f'kamino_{mode}.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    if not summary['loop_gate_pass']:
        raise RuntimeError('Loop closure exceeded 2 mm smoke threshold')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usd', type=Path, default=REPO/'artifacts/benchmark_3sim/flamingo_light_chn4.usda')
    parser.add_argument('--output', type=Path, default=REPO/'artifacts/benchmark_3sim')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seconds', type=float, default=1.0)
    parser.add_argument('--fixed-base', action='store_true')
    run(parser.parse_args())
