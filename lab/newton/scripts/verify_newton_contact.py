"""Check that ground friction changes Kamino contact response, not only a buffer."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import json

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverKamino

from transfer_common import OUT


def main():
    wp.set_device('cuda:0')
    mus=[.4,.9,1.3];builder=newton.ModelBuilder()
    for mu in mus:
        b=newton.ModelBuilder();SolverKamino.register_custom_attributes(b)
        body=b.add_link(xform=wp.transform((0,0,.05),wp.quat_identity()),mass=1.,
            inertia=wp.mat33(.001666667,0.,0.,0.,.001666667,0.,0.,0.,.001666667),label='block')
        j=b.add_joint_free(body);b.add_articulation([j],label='sliding_block')
        material=newton.ModelBuilder.ShapeConfig(density=0.,mu=mu,gap=.001,mu_rolling=0.,mu_torsional=0.)
        b.add_shape_box(body,hx=.05,hy=.05,hz=.05,cfg=material,label=f'block_mu_{mu}')
        b.add_ground_plane(cfg=material,label=f'ground_mu_{mu}');builder.add_world(b)
    model=builder.finalize();model.rigid_contact_max=256
    cfg=SolverKamino.Config.from_model(model);cfg.integrator='euler';cfg.use_fk_solver=False;cfg.use_collision_detector=False
    solver=SolverKamino(model,cfg);s,t=model.state(),model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,s)
    solver.reset(s,config=SolverKamino.ResetConfig.preserve());solver.reset(t,config=SolverKamino.ResetConfig.preserve())
    pipeline=newton.CollisionPipeline(model);contacts=pipeline.contacts();control=model.control()
    steps=40;force=np.zeros((3,6),np.float32);force[:,0]=8.
    for i in range(100+steps):
        s.clear_forces()
        if i>=100:s.body_f.assign(force)
        pipeline.collide(s,contacts);solver.step(s,t,control,contacts,.005);s,t=t,s
    velocities=s.body_qd.numpy()[:,0];results=[]
    for mu,v in zip(mus,velocities):
        expected=max(0.,8.-mu*9.81)*steps*.005
        results.append(dict(mu=mu,force=8.,mass=1.,expected_vx=expected,actual_vx=float(v),
            pass_=abs(float(v)-expected)<.05))
    report={'cases':results,'shape_friction':model.shape_material_mu.numpy().tolist(),
        'all_pass':all(r['pass_'] for r in results),'settle_seconds':.5,'force_seconds':.2}
    (OUT/'newton_contact_support.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not report['all_pass']:raise RuntimeError('Ground friction response differs from analytic expectation')


if __name__=='__main__':main()
