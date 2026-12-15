"""Run the chosen mjlab ONNX in Newton/Kamino, without retraining."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import argparse
import json

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverKamino

from policy_bridge import PolicyBridge, CONFIG
from transfer_common import OUT, finish, row, failed
from smoke_kamino import rotate


def run(args):
    wp.set_device('cuda:0')
    pose=json.loads((OUT/'policy_pose.json').read_text())
    robot=newton.ModelBuilder()
    SolverKamino.register_custom_attributes(robot)
    robot.default_shape_cfg.gap=.001
    robot.add_usd(str(OUT/'flamingo_light_chn4.usda'),floating=True,
        xform=wp.transform((0,0,pose['base_z']),wp.quat_identity()),
        enable_self_collisions=False,load_visual_shapes=False)
    for a in range(robot.shape_count):
        for b in range(a):
            robot.add_shape_collision_filter_pair(a,b)
    for j,label in enumerate(robot.joint_label):
        name=label.rsplit('/',1)[-1]
        if name in pose['joint_positions']:
            robot.joint_q[robot.joint_q_start[j]]=pose['joint_positions'][name]
    base=next(i for i,n in enumerate(robot.body_label) if n.endswith('/base_link'))
    mass=robot.body_mass[base];robot.body_mass[base]+=3.5
    robot.body_inertia[base]*=robot.body_mass[base]/mass
    robot.add_ground_plane()
    builder=newton.ModelBuilder();builder.add_world(robot)
    model=builder.finalize();model.rigid_contact_max=256
    model.shape_gap.fill_(.001);model.shape_material_mu.fill_(.9)
    config=SolverKamino.Config.from_model(model)
    config.use_fk_solver=False;config.use_collision_detector=False
    solver=SolverKamino(model,config)
    state,output=model.state(),model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,state)
    solver.reset(state,config=SolverKamino.ResetConfig.preserve())
    solver.reset(output,config=SolverKamino.ResetConfig.preserve())
    control=model.control();pipeline=newton.CollisionPipeline(model);contacts=pipeline.contacts()
    names=['left_shoulder_joint','right_shoulder_joint','left_wheel_joint','right_wheel_joint']
    joints=[next(i for i,n in enumerate(model.joint_label) if n.endswith('/'+name)) for name in names]
    qi=model.joint_q_start.numpy()[joints];vi=model.joint_qd_start.numpy()[joints]
    bridge=PolicyBridge(args.config);rows=[];traces=[]
    try:
        for step in range(round(args.seconds/.005)):
            q=state.joint_q.numpy()[qi];v=state.joint_qd.numpy()[vi]
            body=state.body_q.numpy()[base];twist=state.body_qd.numpy()[base]
            inverse=body[3:].copy();inverse[:3]*=-1
            gravity=rotate(inverse,np.array([0.,0.,-1.]))
            obs={'dof_pos':q[:2].tolist(),'wheel_pos':q[2:].tolist(),'dof_vel':v.tolist(),
                 'ang_vel':rotate(inverse,twist[3:]).tolist(),'proj_grav':gravity.tolist(),'lin_vel':[0.,0.,0.]}
            result=bridge.step(obs,[0.,0.,0.])
            if 'actor_obs' in result:
                traces.append({'time':step*.005,'obs':result['actor_obs'],'action':result['action']})
            force=np.zeros(model.joint_dof_count,np.float32)
            # Common smooth Coulomb approximation, explicitly recorded below.
            force[vi]=np.array(result['torque'])-np.array([2.,2.,.15,.15])*np.tanh(v/.1)-np.array([.45,.45,.042,.042])*v
            control.joint_f.assign(force);state.clear_forces()
            pipeline.collide(state,contacts)
            solver.step(state,output,control,contacts,.005);state,output=output,state
            body=state.body_q.numpy()[base];inverse=body[3:].copy();inverse[:3]*=-1
            q=state.joint_q.numpy()[qi];v=state.joint_qd.numpy()[vi]
            if not np.isfinite(body).all() or not np.isfinite(q).all():
                raise RuntimeError('Nonfinite simulation state')
            r=row((step+1)*.005,body[:3],rotate(inverse,np.array([0.,0.,-1.])),q.tolist(),v.tolist(),result['action'])
            rows.append(r)
            if failed(r):break
        (OUT/'kamino_flat_s2_20000_trace.json').write_text(json.dumps(traces)+'\n')
        finish('kamino',rows,bridge.metadata,args.seconds,
            ['Reused USD geometry/CoM; per-link masses normalized to v73.',
             'Kamino native armature support not established; no matching-armature claim.',
             'Mechanical friction uses explicit -fric*tanh(qd/0.1)-damping*qd.',
             'No DR; zero command; gap=0.001 m, friction=0.9; nominal initial pose solved from USD.'])
    finally:
        bridge.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=10.)
    parser.add_argument('--config',default=str(CONFIG))
    run(parser.parse_args())
