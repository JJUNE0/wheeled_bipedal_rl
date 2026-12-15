"""Read back the real Flamingo USD -> Newton -> Kamino physics state."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import json

import numpy as np
from pxr import UsdPhysics
from scipy.spatial.transform import Rotation

from transfer_common import OUT


def audit(sim, native_mechanics, result_name):
    backend=sim.backend_manager.backend;model=backend.model;kamino=backend.solver._model_kamino
    masses=model.body_mass.numpy();com=model.body_com.numpy();inertia=model.body_inertia.numpy()
    bodies=[];checks=[]
    def check(name,actual,expected,tol=1e-6):
        error=float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
        checks.append(dict(name=name,error=error,pass_=error<tol))
    for i,label in enumerate(model.body_label):
        p=sim.stage.GetPrimAtPath(label)
        if not p:raise RuntimeError(f'Cannot map native body back to USD: {label}')
        api=UsdPhysics.MassAPI(p);mass=api.GetMassAttr().Get();center=api.GetCenterOfMassAttr().Get()
        principal=api.GetPrincipalAxesAttr().Get();diag=api.GetDiagonalInertiaAttr().Get()
        r=Rotation.from_quat([*principal.GetImaginary(),principal.GetReal()]).as_matrix()
        tensor=r@np.diag(diag)@r.T
        check(label+'/mass',masses[i],mass)
        check(label+'/com',com[i],center)
        check(label+'/inertia',inertia[i],tensor)
        bodies.append(dict(name=label,mass=float(masses[i]),com=com[i].tolist(),inertia=inertia[i].tolist()))
    check('Kamino mass forwarding',kamino.bodies.m_i.numpy(),masses)
    check('Kamino CoM forwarding',kamino.bodies.i_r_com_i.numpy(),com)
    check('Kamino inertia forwarding',kamino.bodies.i_I_i.numpy(),inertia)
    check('total mass',masses.sum(),8.73067555,tol=1e-5)
    gravity=model.gravity.numpy()
    check('gravity',gravity,np.broadcast_to([0.,0.,-9.81],gravity.shape))
    check('physics dt',backend.solver_dt,.005)
    for name,field in [('armature','a_j'),('damping','b_j'),('friction','f_j')]:
        check('Kamino '+name+' forwarding',getattr(kamino.joints,field).numpy(),getattr(model,'joint_'+name).numpy())
    starts=model.joint_qd_start.numpy();joints=[]
    for j,label in enumerate(model.joint_label):
        if native_mechanics and label.endswith('_caster_joint'):
            i=starts[j]
            check(label+'/caster armature',float(model.joint_armature.numpy()[i]),.001)
            check(label+'/caster damping',float(model.joint_damping.numpy()[i]),.001)
        if not label.endswith(('_shoulder_joint','_wheel_joint')):continue
        i=starts[j];sh='shoulder' in label
        a=float(model.joint_armature.numpy()[i]);d=float(model.joint_damping.numpy()[i]);f=float(model.joint_friction.numpy()[i])
        if native_mechanics:
            check(label+'/mechanical damping',d,.45 if sh else .042)
            check(label+'/Coulomb friction',f,2. if sh else .15)
        check(label+'/native proportional gain',float(model.joint_target_ke.numpy()[i]),0.)
        check(label+'/native derivative gain',float(model.joint_target_kd.numpy()[i]),0.)
        joints.append(dict(name=label,armature=a,damping=d,friction=f,
            engine_effort_budget=float(model.joint_effort_limit.numpy()[i]),
            lower=float(model.joint_limit_lower.numpy()[i]),upper=float(model.joint_limit_upper.numpy()[i])))
    mu=model.shape_material_mu.numpy();gap=model.shape_gap.numpy()
    check('all shape friction',mu,np.full_like(mu,.9))
    check('all shape gaps',gap,np.full_like(gap,.001))
    report=dict(bodies=bodies,joints=joints,total_mass=float(masses.sum()),
        gravity=gravity.tolist(),solver_dt=backend.solver_dt,
        shape_friction=mu.tolist(),shape_gap=gap.tolist(),native_mechanics=native_mechanics,
        checks=checks,all_pass=all(c['pass_'] for c in checks),
        motor_limits='PacketPd limits 35/17 Nm; engine budget deliberately 1000; native gains zero',
        software_shoulder_limits=[-.77,.07])
    (OUT/(result_name+'_physics_audit.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('PHYSICS AUDIT:',json.dumps({'all_pass':report['all_pass'],'total_mass':report['total_mass'],
        'checks':len(checks),'joints':joints,'shape_friction':mu.tolist(),'shape_gap':gap.tolist()}),flush=True)
    failures=[c for c in checks if not c['pass_']]
    if failures:raise RuntimeError(f'Physics audit failed: {failures}')
    return report
