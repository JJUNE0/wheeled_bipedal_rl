"""Generate passive-joint reset fits in the reused USD's own geometry."""
import json
import numpy as np
from scipy.optimize import least_squares
import prepare_policy_pose as pose

fits={}
for side in ('left','right'):
    angles=np.linspace(-.77,.07,100)
    def solve(q):
        shoulder=pose.child(np.eye(4),side+'_shoulder_joint',q)
        def residual(x):
            leg=pose.child(shoulder,side+'_leg_joint',x[0]);upper=pose.child(np.eye(4),side+'_upper_joint',x[1])
            return (upper@pose.frame(side+'_lower_joint',0))[:3,3]-(leg@pose.frame(side+'_lower_joint',1))[:3,3]
        return least_squares(residual,[1.,q],gtol=1e-12,xtol=1e-12,ftol=1e-12).x
    exact=np.array([solve(q) for q in angles])
    fits[side]=[np.polynomial.polynomial.polyfit(angles,exact[:,i],7).tolist() for i in range(2)]
    error=max(abs(np.polynomial.polynomial.polyval(angles,fits[side][i])-exact[:,i]).max() for i in range(2))
    if error>.001:raise RuntimeError(f'Passive reset fit error: {side}: {error}')
(pose.folder/'usd_passive_fit.json').write_text(json.dumps(fits,indent=2)+'\n')
print(pose.folder/'usd_passive_fit.json')
