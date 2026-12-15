"""Headless IsaacLab 2.3.1/PhysX asset smoke, using provisional torque PD."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--usd', type=Path, default=REPO/'artifacts/benchmark_3sim/flamingo_light_chn4.usda')
parser.add_argument('--output', type=Path, default=REPO/'artifacts/benchmark_3sim')
parser.add_argument('--fixed-base', action='store_true')
parser.add_argument('--seconds', type=float, default=1.0)
parser.add_argument('--fast-exit', action='store_true', help='Skip known hanging Kit 4.5 teardown after saving smoke results')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
app = launcher.app

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils.math import quat_apply
from pxr import UsdGeom, UsdPhysics


def run():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args.device))
    # A local static ground avoids Nucleus asset loading during a headless
    # smoke test (the stock grid environment may hang during Kit shutdown).
    ground = UsdGeom.Mesh.Define(sim.stage, '/World/Ground')
    ground.CreatePointsAttr([(-20,-20,0),(20,-20,0),(20,20,0),(-20,20,0)])
    ground.CreateFaceVertexCountsAttr([4])
    ground.CreateFaceVertexIndicesAttr([0,1,2,3])
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    robot = Articulation(ArticulationCfg(
        prim_path='/World/Robot',
        spawn=sim_utils.UsdFileCfg(usd_path=str(args.usd), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=args.fixed_base, enabled_self_collisions=False,
                solver_position_iteration_count=32, solver_velocity_iteration_count=8)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, 0.35), joint_pos={'.*': 0.0}),
        actuators={'external': IdealPDActuatorCfg(joint_names_expr=['.*'],
            stiffness=0.0, damping=0.0, effort_limit=1000.0, velocity_limit=1000.0)},
    ))
    sensor = ContactSensor(ContactSensorCfg(prim_path='/World/Robot/.*', update_period=0.0))
    sim.reset()
    robot.update(0.005)
    base = robot.body_names.index('base_link')
    masses = robot.root_physx_view.get_masses()
    inertias = robot.root_physx_view.get_inertias()
    old_mass = masses[0, base].clone()
    masses[0, base] += 3.5
    inertias[0, base] *= masses[0, base]/old_mass
    ids = torch.tensor([0], device='cpu')
    robot.root_physx_view.set_masses(masses, ids)
    robot.root_physx_view.set_inertias(inertias, ids)
    sh = [robot.joint_names.index(s+'_shoulder_joint') for s in ('left', 'right')]
    wh = [robot.joint_names.index(s+'_wheel_joint') for s in ('left', 'right')]
    loops = []
    for name in ('left_lower_joint', 'right_lower_joint'):
        p = sim.stage.GetPrimAtPath('/World/Robot/joints/'+name)
        bodies = [p.GetRelationship('physics:body'+str(i)).GetTargets()[0].name for i in (0, 1)]
        anchors = [torch.tensor(list(p.GetAttribute('physics:localPos'+str(i)).Get()), device=robot.device).reshape(1,3) for i in (0,1)]
        loops.append(([robot.body_names.index(n) for n in bodies], anchors))
    rows, contact_bodies = [], set()
    for step in range(round(args.seconds/0.005)):
        target = -0.62 * min((step+1)*0.005/0.5, 1)
        force = torch.zeros_like(robot.data.joint_pos)
        vel = robot.data.joint_vel[:, sh]
        pd = 81.5*(target-robot.data.joint_pos[:, sh])-1.12*vel
        force[:, sh] = torch.minimum(torch.maximum(pd, -(35-1.65*torch.clamp(-vel,min=0)).clamp(min=0)), (35-1.65*vel.clamp(min=0)).clamp(min=0))
        force[:, wh] = (-0.84*robot.data.joint_vel[:, wh]).clamp(-17,17)
        robot.set_joint_effort_target(force)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(0.005)
        sensor.update(0.005)
        poses = robot.data.body_state_w
        if not torch.isfinite(poses).all():
            raise RuntimeError('Nonfinite body state')
        residuals = []
        for (a,b), (x,y) in loops:
            pa = poses[:,a,:3]+quat_apply(poses[:,a,3:7], x)
            pb = poses[:,b,:3]+quat_apply(poses[:,b,3:7], y)
            residuals.append(torch.linalg.vector_norm(pa-pb).item())
        active = torch.linalg.vector_norm(sensor.data.net_forces_w[0],dim=-1)>0.01
        contact_bodies.update(n for n,active_ in zip(sensor.body_names,active.tolist()) if active_)
        rows.append(dict(time=(step+1)*0.005,base_z=poses[0,base,2].item(),
            left_sh=robot.data.joint_pos[0,sh[0]].item(),right_sh=robot.data.joint_pos[0,sh[1]].item(),
            loop_error_m=max(residuals), contacting_bodies=int(active.sum().item())))
    mode = 'fixed' if args.fixed_base else 'floating'
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/f'physx_{mode}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(mode=mode, seconds=args.seconds, dt=0.005, steps=len(rows),
        mass=masses.sum().item(),max_loop_error_m=max(r['loop_error_m'] for r in rows),
        contact_bodies=sorted(contact_bodies),final=rows[-1],
        scope='asset smoke only: ramped provisional PD; no PacketPd, delay, friction or armature parity')
    summary['loop_gate_pass']=summary['max_loop_error_m']<0.002
    (args.output/f'physx_{mode}.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    if not args.fast_exit:
        sim.stop()
    if not summary['loop_gate_pass']:
        raise RuntimeError('Loop closure exceeded 2 mm smoke threshold')


try:
    run()
finally:
    # Optional explicit process exit: Kit 4.5 native teardown hangs here and
    # holds the GIL, so a Python timer cannot reliably bound shutdown.
    if args.fast_exit:
        error = sys.exc_info()
        exit_code = 1 if error[0] else 0
        if error[0]:
            traceback.print_exception(*error)
        args.output.mkdir(parents=True, exist_ok=True)
        mode = 'fixed' if args.fixed_base else 'floating'
        (args.output/f'physx_{mode}_shutdown.json').write_text(json.dumps(
            {'explicit_fast_exit': True, 'exit_code': exit_code})+'\n')
        print('Skipping Kit teardown (--fast-exit).', flush=True)
        sys.stderr.flush()
        os._exit(exit_code)
    app.close(wait_for_replicator=False)
