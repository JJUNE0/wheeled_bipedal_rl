"""Run the same mjlab policy through IsaacLab3's Newton/Kamino integration."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import argparse
import json

import torch
from pxr import UsdGeom, UsdPhysics
from isaaclab.app import add_launcher_args, launch_simulation
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.cloner.clone_plan import make_clone_plan
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab_newton.physics import NewtonCfg, KaminoPADMMSolverCfg, NewtonShapeCfg

from policy_bridge import PolicyBridge, CONFIG
from transfer_common import OUT, finish, row, failed
from audit_newton_robot import audit


def run(args):
    pose=json.loads((OUT/'policy_pose.json').read_text())
    cfg=sim_utils.SimulationCfg(dt=.005,device=args.device,
        physics=NewtonCfg(solver_cfg=KaminoPADMMSolverCfg(use_fk_solver=True,max_contacts_per_world=256,integrator='euler'),
            use_cuda_graph=False,default_shape_cfg=NewtonShapeCfg(gap=.001,mu=.9)))
    with launch_simulation(cfg,args):
        sim=sim_utils.SimulationContext(cfg)
        ground=UsdGeom.Mesh.Define(sim.stage,'/World/Ground')
        ground.CreatePointsAttr([(-20,-20,0),(20,-20,0),(20,20,0),(-20,20,0)])
        ground.CreateFaceVertexCountsAttr([4]);ground.CreateFaceVertexIndicesAttr([0,1,2,3])
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        sim_utils.create_prim('/World/env_0','Xform')
        robot=Articulation(ArticulationCfg(prim_path='/World/env_0/Robot',
            spawn=sim_utils.UsdFileCfg(usd_path=str(OUT/'flamingo_light_chn4.usda'),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,pose['base_z']),
                joint_pos={**pose['joint_positions'],'.*_wheel_joint':0.,'.*_caster_joint':0.}),
            actuators={'external':IdealPDActuatorCfg(joint_names_expr=['.*_shoulder_joint','.*_wheel_joint'],
                stiffness=0.,damping=0.,effort_limit_sim=1000.,velocity_limit_sim=1000.,
                armature={'.*_shoulder_joint':args.shoulder_armature,'.*_wheel_joint':args.wheel_armature})}))
        p=sim.stage.GetPrimAtPath('/World/env_0/Robot/base_link');m=UsdPhysics.MassAPI(p)
        old=m.GetMassAttr().Get();m.GetMassAttr().Set(old+3.5)
        m.GetDiagonalInertiaAttr().Set(m.GetDiagonalInertiaAttr().Get()*((old+3.5)/old))
        sim.set_clone_plan(make_clone_plan((robot.cfg,AssetBaseCfg(prim_path='/World/Ground')),
            ((0,),),1,shared_assets=(1,),env_template='/World/env_{}'))
        sim.backend_manager.instantiate_builder_from_stage()
        if args.mechanics=='native':
            builder=sim.backend_manager.builder
            for j,label in enumerate(builder.joint_label):
                if label.endswith(('_shoulder_joint','_wheel_joint')):
                    i=builder.joint_qd_start[j];sh='shoulder' in label
                    # Allocate mechanical dynamics/friction before solver
                    # construction; crossing zero later may change its structure.
                    builder.joint_damping[i]=.45 if sh else .042
                    builder.joint_friction[i]=2. if sh else .15
                elif label.endswith('_caster_joint'):
                    i=builder.joint_qd_start[j]
                    builder.joint_armature[i]=.001
                    builder.joint_damping[i]=.001
        sim.reset()
        robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        robot.reset();robot.update(.005)
        names=['left_shoulder_joint','right_shoulder_joint','left_wheel_joint','right_wheel_joint']
        ji=[robot.joint_names.index(n) for n in names]
        model=sim.backend_manager.backend.model
        armatures=model.joint_armature.numpy()
        starts=model.joint_qd_start.numpy()
        actual={}
        for name in names:
            j=next(i for i,n in enumerate(model.joint_label) if n.endswith('/'+name))
            actual[name]=float(armatures[starts[j]])
            expected=args.shoulder_armature if 'shoulder' in name else args.wheel_armature
            if abs(actual[name]-expected)>1e-7:
                raise RuntimeError(f'Armature was not applied: {name}: {actual[name]} vs {expected}')
        print('VERIFIED native model armature:',json.dumps(actual),flush=True)
        physics_audit=audit(sim,args.mechanics=='native',args.result_name)
        bridge=PolicyBridge(args.config);rows=[];traces=[]
        try:
            for step in range(round(args.seconds/.005)):
                q=robot.data.joint_pos.torch[0,ji].tolist();v=robot.data.joint_vel.torch[0,ji]
                obs={'dof_pos':q[:2],'wheel_pos':q[2:],'dof_vel':v.tolist(),
                    'ang_vel':robot.data.root_ang_vel_b.torch[0].tolist(),
                    'proj_grav':robot.data.projected_gravity_b.torch[0].tolist(),'lin_vel':[0.,0.,0.]}
                result=bridge.step(obs,[0.,0.,0.])
                if 'actor_obs' in result:traces.append({'time':step*.005,'obs':result['actor_obs'],'action':result['action']})
                force=torch.zeros_like(robot.data.joint_pos.torch)
                f=torch.tensor([2.,2.,.15,.15],device=args.device);d=torch.tensor([.45,.45,.042,.042],device=args.device)
                force[0,ji]=torch.tensor(result['torque'],device=args.device)
                if args.mechanics=='explicit':
                    force[0,ji]-=f*torch.tanh(v/.1)+d*v
                robot.actuators.target_command.set_effort_index(value=force)
                robot.write_data_to_sim();sim.step(render=False);robot.update(.005)
                if not torch.isfinite(robot.data.root_state_w.torch).all():
                    raise RuntimeError('Nonfinite simulation state')
                r=row((step+1)*.005,robot.data.root_pos_w.torch[0].tolist(),robot.data.projected_gravity_b.torch[0].tolist(),
                    robot.data.joint_pos.torch[0,ji].tolist(),robot.data.joint_vel.torch[0,ji].tolist(),result['action'])
                rows.append(r)
                if failed(r):break
            bridge.metadata['model_armature']=actual
            bridge.metadata['mechanical_model']=args.mechanics
            (OUT/(args.result_name+'_flat_s2_20000_trace.json')).write_text(json.dumps(traces)+'\n')
            finish(args.result_name,rows,bridge.metadata,args.seconds,
                ['IsaacLab3 NewtonCfg + KaminoPADMMSolverCfg; native actuator effort commands.',
                 'Native model armature values verified; full robot dynamics parity not yet established.',
                 f'Mechanical friction/damping mode: {args.mechanics}; no DR; zero command.'])
        finally:
            bridge.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=10.)
    parser.add_argument('--config',default=str(CONFIG))
    parser.add_argument('--shoulder-armature',type=float,default=0.040)
    parser.add_argument('--wheel-armature',type=float,default=0.010)
    parser.add_argument('--result-name',default='isaaclab3_kamino_identified')
    parser.add_argument('--mechanics',choices=['native','explicit'],default='native')
    add_launcher_args(parser)
    run(parser.parse_args())
