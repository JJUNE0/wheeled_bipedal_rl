"""Solve a loop-consistent -0.62 shoulder pose in the reused USD's frames."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom

from prepare_usd import REPO

folder = REPO/'artifacts/benchmark_3sim'
stage = Usd.Stage.Open(str(folder/'flamingo_light_chn4.usda'))
for p in list(stage.Traverse()):
    if p.IsInstance():
        p.SetInstanceable(False)
root = str(stage.GetDefaultPrim().GetPath())


def frame(joint, index):
    p = stage.GetPrimAtPath(root+'/joints/'+joint)
    q = p.GetAttribute(f'physics:localRot{index}').Get()
    result = np.eye(4)
    result[:3,:3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
    result[:3,3] = p.GetAttribute(f'physics:localPos{index}').Get()
    return result


def child(parent, joint, angle):
    r = np.eye(4)
    r[:3,:3] = Rotation.from_rotvec([0,0,angle]).as_matrix()
    return parent @ frame(joint,0) @ r @ np.linalg.inv(frame(joint,1))


positions, bodies, residuals = {}, {}, {}
for side in ('left','right'):
    shoulder = child(np.eye(4),side+'_shoulder_joint',-0.62)
    def poses(x):
        return child(shoulder,side+'_leg_joint',x[0]), child(np.eye(4),side+'_upper_joint',x[1])
    def residual(x):
        leg, upper = poses(x)
        loop=side+'_lower_joint'
        return (upper @ frame(loop,0))[:3,3]-(leg @ frame(loop,1))[:3,3]
    fit=least_squares(residual,[0.95,-0.62],xtol=1e-12,ftol=1e-12,gtol=1e-12)
    leg,upper=poses(fit.x)
    residuals[side]=float(np.linalg.norm(residual(fit.x)))
    if residuals[side]>1e-4:
        raise RuntimeError(f'Cannot initialize USD loop: {side} {residuals[side]}')
    positions.update({side+'_shoulder_joint':-0.62,side+'_leg_joint':float(fit.x[0]),side+'_upper_joint':float(fit.x[1])})
    bodies[side+'_wheel_link']=child(leg,side+'_wheel_joint',0)
cache=UsdGeom.XformCache()
bottoms=[]
for name, pose in bodies.items():
    body=stage.GetPrimAtPath(root+'/'+name)
    authored_body=np.array(cache.GetLocalToWorldTransform(body)).T
    for p in Usd.PrimRange(body):
        if p.IsA(UsdGeom.Mesh) and '/collisions/' in str(p.GetPath()):
            points=np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
            local=np.linalg.inv(authored_body) @ np.array(cache.GetLocalToWorldTransform(p)).T
            world=pose @ local
            bottoms.append(float((points @ world[:3,:3].T+world[:3,3])[:,2].min()))
result={'joint_positions':positions,'base_z':-min(bottoms)+0.001,'loop_residual_m':residuals,
        'initial_wheel_clearance_m':0.001,'source':'reused USD kinematics; not XML polynomial'}
(folder/'policy_pose.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
