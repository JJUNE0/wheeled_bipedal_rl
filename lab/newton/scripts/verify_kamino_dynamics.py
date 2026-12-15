"""Check installed Kamino armature/damping/friction against a 1-DOF analytic model."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import json
import math

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverKamino

from transfer_common import OUT

CASES=[
    dict(name='armature_zero',armature=0.,damping=0.,friction=0.,torque=1.),
    dict(name='armature_identified',armature=.040,damping=0.,friction=0.,torque=1.),
    dict(name='armature_dr_low',armature=.018,damping=0.,friction=0.,torque=1.),
    dict(name='armature_dr_high',armature=.052,damping=0.,friction=0.,torque=1.),
    dict(name='native_viscous_damping',armature=.040,damping=.45,friction=0.,torque=1.),
    dict(name='native_coulomb_stiction',armature=.040,damping=0.,friction=2.,torque=1.),
    dict(name='native_coulomb_motion',armature=.040,damping=0.,friction=2.,torque=3.),
]


def main():
    wp.set_device('cuda:0')
    builder=newton.ModelBuilder(gravity=(0.,0.,0.))
    for case in CASES:
        one=newton.ModelBuilder(gravity=(0.,0.,0.))
        SolverKamino.register_custom_attributes(one)
        body=one.add_link(mass=1.,com=wp.vec3(0.),inertia=wp.mat33(.01,0.,0.,0.,.01,0.,0.,0.,.01),label='rotor')
        j=one.add_joint_revolute(-1,body,axis=newton.Axis.Z,
            armature=case['armature'],damping=case['damping'],friction=case['friction'],
            target_ke=0.,target_kd=0.,effort_limit=100.,actuator_mode=newton.JointTargetMode.EFFORT,label='hinge')
        one.add_articulation([j],label=case['name'])
        builder.add_world(one)
    model=builder.finalize()
    config=SolverKamino.Config.from_model(model)
    config.integrator='euler';config.use_fk_solver=False;config.use_collision_detector=False
    solver=SolverKamino(model,config)
    state,output=model.state(),model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,state)
    solver.reset(state,config=SolverKamino.ResetConfig.preserve())
    solver.reset(output,config=SolverKamino.ResetConfig.preserve())
    control=model.control();control.joint_f.assign(np.array([c['torque'] for c in CASES],np.float32))
    dt=.005;steps=20
    for _ in range(steps):
        state.clear_forces();solver.step(state,output,control,None,dt);state,output=output,state
    actual=state.joint_qd.numpy()
    results=[]
    for i,c in enumerate(CASES):
        inertia=.01+c['armature'];torque=max(0.,c['torque']-c['friction'])
        expected=torque*steps*dt/inertia
        if c['damping']:
            b=c['damping'];expected=torque/b*(1-(inertia/(inertia+b*dt))**steps)
        error=abs(float(actual[i])-expected)
        results.append({**c,'model_armature':float(model.joint_armature.numpy()[i]),
            'expected_qd':expected,'actual_qd':float(actual[i]),'abs_error':error,
            'pass':error<max(1e-3,.01*expected)})
    # Positive-to-positive update is the relevant operation for the planned
    # armature DR. The solver's structural checks forbid crossing zero after
    # construction, so allocate armature before creating the solver.
    changed=model.joint_armature.numpy();changed[1]=.052
    model.joint_armature.assign(changed)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    solver.reset(state);solver.reset(output)
    for _ in range(steps):
        state.clear_forces();solver.step(state,output,control,None,dt);state,output=output,state
    updated=float(state.joint_qd.numpy()[1]);expected=steps*dt/(.01+.052)
    runtime={'change':[.040,.052],'expected_qd':expected,'actual_qd':updated,
        'pass':abs(updated-expected)<.01*expected}
    summary={'solver':'installed Newton SolverKamino','device':'cuda:0','rotor_inertia':.01,
        'dt':dt,'duration':dt*steps,'cases':results,'positive_runtime_update':runtime,
        'all_pass':all(c['pass'] for c in results) and runtime['pass']}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'kamino_dynamics_support.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    if not summary['all_pass']:raise RuntimeError('Kamino dynamics response differs from analytic model')


if __name__=='__main__':main()
