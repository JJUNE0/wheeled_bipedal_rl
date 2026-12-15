"""GPU response checks for mass, inertia, CoM and 64 per-world mechanical samples."""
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
    cases=[]
    for m in (1.,2.):cases.append(dict(name=f'mass_{m}',kind='slider',mass=m,iz=.01,com=[0,0,0],arm=0.,damp=0.,fric=0.,force=1.))
    for iz in (.01,.02):cases.append(dict(name=f'inertia_{iz}',kind='rotor',mass=2.,iz=iz,com=[0,0,0],arm=0.,damp=0.,fric=0.,force=1.))
    cases.append(dict(name='com_offset',kind='rotor',mass=2.,iz=.01,com=[.1,0,0],arm=0.,damp=0.,fric=0.,force=1.))
    rng=np.random.default_rng(42)
    for i in range(64):
        m=float(rng.uniform(1.76,2.24))
        cases.append(dict(name=f'dr_{i}',kind='rotor',mass=m,iz=float(.01*m/2*rng.uniform(.88,1.12)),
            com=rng.uniform(-.02,.02,3).tolist(),arm=float(rng.uniform(.018,.052)),
            damp=float(rng.uniform(.1,.8)),fric=float(rng.uniform(.3,3.5)),force=5.))
    b=newton.ModelBuilder(gravity=(0.,0.,0.))
    for c in cases:
        one=newton.ModelBuilder(gravity=(0.,0.,0.));SolverKamino.register_custom_attributes(one)
        iz=c['iz'];body=one.add_link(mass=c['mass'],com=wp.vec3(*c['com']),
            inertia=wp.mat33(iz,0.,0.,0.,iz,0.,0.,0.,iz),label='test_body')
        add=one.add_joint_prismatic if c['kind']=='slider' else one.add_joint_revolute
        j=add(-1,body,axis=newton.Axis.X if c['kind']=='slider' else newton.Axis.Z,
            armature=c['arm'],damping=c['damp'],friction=c['fric'],
            effort_limit=100.,actuator_mode=newton.JointTargetMode.EFFORT,label='joint')
        one.add_articulation([j],label=c['name']);b.add_world(one)
    model=b.finalize();cfg=SolverKamino.Config.from_model(model)
    cfg.integrator='euler';cfg.use_fk_solver=False;cfg.use_collision_detector=False
    solver=SolverKamino(model,cfg);s,t=model.state(),model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,s)
    solver.reset(s,config=SolverKamino.ResetConfig.preserve());solver.reset(t,config=SolverKamino.ResetConfig.preserve())
    control=model.control();control.joint_f.assign(np.array([c['force'] for c in cases],np.float32))
    for _ in range(20):s.clear_forces();solver.step(s,t,control,None,.005);s,t=t,s
    v=s.joint_qd.numpy();results=[]
    for i,c in enumerate(cases):
        effective=c['mass'] if c['kind']=='slider' else c['iz']+c['mass']*(c['com'][0]**2+c['com'][1]**2)+c['arm']
        force=c['force']-c['fric'];expected=force*.1/effective
        if c['damp']:expected=force/c['damp']*(1-(effective/(effective+.005*c['damp']))**20)
        err=abs(float(v[i])-expected)
        results.append({**c,'expected_velocity':expected,'actual_velocity':float(v[i]),'error':err,'pass':err<max(.001,.01*abs(expected))})
    def stats(a):return dict(min=float(np.min(a)),max=float(np.max(a)),mean=float(np.mean(a)))
    fields={'mass':model.body_mass.numpy(),'inertia_zz':model.body_inertia.numpy()[:,2,2],
        'armature':model.joint_armature.numpy(),'damping':model.joint_damping.numpy(),'friction':model.joint_friction.numpy()}
    stats64={n:stats(a[5:]) for n,a in fields.items()}
    stats64['com']={axis:stats(model.body_com.numpy()[5:,i]) for i,axis in enumerate('xyz')}
    all_pass=all(c['pass'] for c in results)
    report={'device':'cuda:0','dt':.005,'duration':.1,'cases':results,'dr_worlds':64,
        'dr_buffer_stats':stats64,'all_pass':all_pass,
        'scope':'per-world physics response; does not implement the full robot training DR event'}
    (OUT/'newton_inertial_support.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'all_pass':all_pass,'cases':len(results),'dr_buffer_stats':stats64,'basic_results':results[:5]},indent=2),flush=True)
    if not all_pass:raise RuntimeError('Newton inertial response failed')


if __name__=='__main__':main()
