"""Run flat_s2_20000 ONNX in IsaacLab/PhysX, without retraining."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import argparse
import json
import os
import sys
import traceback

from isaaclab.app import AppLauncher
from policy_bridge import PolicyBridge, CONFIG
from transfer_common import OUT, finish, row, failed

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--seconds',type=float,default=10.)
parser.add_argument('--config',default=str(CONFIG))
parser.add_argument('--fast-exit',action='store_true')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args();launcher=AppLauncher(args);app=launcher.app

import torch
from pxr import UsdGeom, UsdPhysics, UsdShade
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import IdealPDActuatorCfg


def run():
    pose=json.loads((OUT/'policy_pose.json').read_text())
    sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005,device=args.device))
    ground=UsdGeom.Mesh.Define(sim.stage,'/World/Ground')
    ground.CreatePointsAttr([(-20,-20,0),(20,-20,0),(20,20,0),(-20,20,0)])
    ground.CreateFaceVertexCountsAttr([4]);ground.CreateFaceVertexIndicesAttr([0,1,2,3])
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    material=UsdShade.Material.Define(sim.stage,'/World/GroundMaterial')
    physics_material=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(.9);physics_material.CreateDynamicFrictionAttr(.9)
    physics_material.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(material,materialPurpose='physics')
    robot=Articulation(ArticulationCfg(prim_path='/World/Robot',
        spawn=sim_utils.UsdFileCfg(usd_path=str(OUT/'flamingo_light_chn4.usda'),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                solver_position_iteration_count=32,solver_velocity_iteration_count=8)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,pose['base_z']),
            joint_pos={**pose['joint_positions'],'.*_wheel_joint':0.,'.*_caster_joint':0.}),
        actuators={'external':IdealPDActuatorCfg(joint_names_expr=['.*'],
            stiffness=0.,damping=0.,friction=0.,effort_limit=1000.,velocity_limit=1000.,
            armature={'.*_shoulder_joint':.04,'.*_wheel_joint':.01,'.*_leg_joint':0.,'.*_upper_joint':0.,'.*_caster_joint':.001})} ))
    sim.reset()
    robot.write_root_pose_to_sim(robot.data.default_root_state[:,:7].clone())
    robot.write_root_velocity_to_sim(robot.data.default_root_state[:,7:].clone())
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),robot.data.default_joint_vel.clone())
    robot.reset();robot.update(.005)
    base=robot.body_names.index('base_link')
    mass=robot.root_physx_view.get_masses();inertia=robot.root_physx_view.get_inertias()
    old=mass[0,base].clone();mass[0,base]+=3.5;inertia[0,base]*=mass[0,base]/old
    ids=torch.tensor([0],device='cpu')
    robot.root_physx_view.set_masses(mass,ids);robot.root_physx_view.set_inertias(inertia,ids)
    names=['left_shoulder_joint','right_shoulder_joint','left_wheel_joint','right_wheel_joint']
    ji=[robot.joint_names.index(n) for n in names]
    bridge=PolicyBridge(args.config);rows=[];traces=[]
    try:
        for step in range(round(args.seconds/.005)):
            q=robot.data.joint_pos[0,ji].tolist();v=robot.data.joint_vel[0,ji]
            obs={'dof_pos':q[:2],'wheel_pos':q[2:],'dof_vel':v.tolist(),
                'ang_vel':robot.data.root_ang_vel_b[0].tolist(),
                'proj_grav':robot.data.projected_gravity_b[0].tolist(),'lin_vel':[0.,0.,0.]}
            result=bridge.step(obs,[0.,0.,0.])
            if 'actor_obs' in result:
                traces.append({'time':step*.005,'obs':result['actor_obs'],'action':result['action']})
            force=torch.zeros_like(robot.data.joint_pos)
            f=torch.tensor([2.,2.,.15,.15],device=robot.device);d=torch.tensor([.45,.45,.042,.042],device=robot.device)
            force[0,ji]=torch.tensor(result['torque'],device=robot.device)-f*torch.tanh(v/.1)-d*v
            robot.set_joint_effort_target(force);robot.write_data_to_sim()
            sim.step(render=False);robot.update(.005)
            if not torch.isfinite(robot.data.root_state_w).all():
                raise RuntimeError('Nonfinite simulation state')
            r=row((step+1)*.005,robot.data.root_pos_w[0].tolist(),robot.data.projected_gravity_b[0].tolist(),
                robot.data.joint_pos[0,ji].tolist(),robot.data.joint_vel[0,ji].tolist(),result['action'])
            rows.append(r)
            if failed(r):break
        (OUT/'physx_flat_s2_20000_trace.json').write_text(json.dumps(traces)+'\n')
        finish('physx',rows,bridge.metadata,args.seconds,
            ['Reused USD geometry/CoM; per-link masses normalized to v73.',
             'Shoulder armature 0.04; wheel armature 0.01 (native PhysX).',
             'Mechanical friction uses explicit -fric*tanh(qd/0.1)-damping*qd.',
             'No DR; zero command; contact offset=0.001 m, ground friction=0.9.'])
    finally:
        bridge.close()


try:
    run()
finally:
    if args.fast_exit:
        error=sys.exc_info()
        if error[0]:traceback.print_exception(*error)
        print('Skipping known hanging Kit teardown (--fast-exit).',flush=True)
        sys.stderr.flush();os._exit(1 if error[0] else 0)
    app.close(wait_for_replicator=False)
