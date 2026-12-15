"""Exercise the actual SDK/sim2sim controller used by the Newton policy runner."""
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np

from policy_bridge import RUNTIME, CONFIG
sys.path.insert(0,str(RUNTIME))
from sdk.flamingo_light.f4_light_sdk.extensions import load_config
from sim2sim.flamingo_light.physics import load_physics, FlamingoActionAdapter
from transfer_common import OUT


cfg=load_physics('identified',load_config(CONFIG))
a=FlamingoActionAdapter(cfg)
actual=dict(kp=a.kp.tolist(),kd=a.kd.tolist(),limits=a.limit.tolist(),back_emf=a.sh_back_emf_slope,
    delay=cfg['control']['delay_substeps'],packet_substeps=a.packet_substeps,firmware_kp=a.fw_kp,
    firmware_kd=a.fw_kd,firmware_effort=a.fw_eff,firmware_wheel_kd=a.fw_wh_kd,firmware_wheel_effort=a.fw_wh_eff)
checks=[]
def check(name,observed,expected):
    error=float(np.max(np.abs(np.asarray(observed)-np.asarray(expected))))
    checks.append(dict(name=name,observed=np.asarray(observed).tolist(),expected=np.asarray(expected).tolist(),error=error,pass_=error<1e-4))
check('shoulder/wheel kp',a.kp,[81.5,81.5,0,0]);check('PD kd',a.kd,[1.12,1.12,.84,.84])
check('motor limits',a.limit,[35,35,17,17]);check('back emf',a.sh_back_emf_slope,1.65)
check('timing',[actual['delay'],actual['packet_substeps']],[1,4])
zero=np.zeros(4,np.float32)
a=FlamingoActionAdapter(cfg)
check('firmware target window',a.compute_packet(np.array([10,-10,100,-100]),zero,zero,0),[32.6,-32.6,9.52,-9.52])
for name,v,target,expected in [('positive motoring',10,10,18.5),('positive-speed braking',10,-10,-30.21666667),
                              ('negative motoring',-10,-10,-18.5),('negative-speed braking',-10,10,30.21666667)]:
    a=FlamingoActionAdapter(cfg)
    check(name,a.compute_packet(np.array([target,target,0,0]),zero,np.array([v,v,0,0]),0)[:2],[expected]*2)
a=FlamingoActionAdapter(cfg);a.kp[:2]*=1.15
check('stall clamp under high-kp DR',a.compute_packet(np.array([10,-10,0,0]),zero,zero,0)[:2],[35,-35])
a=FlamingoActionAdapter(cfg);pending=deque([np.zeros(4)]);observed=[]
for tick in range(8):
    target=np.array([.1 if tick<4 else -.1]*2+[0,0])
    pending.append(target);observed.append(float(a.compute_packet(pending.popleft(),zero,zero,1)[0]))
check('5ms delay + 20ms packet hold',observed,[0,8.15,8.15,8.15,8.15,-8.15,-8.15,-8.15])
report={'parameters':actual,'checks':checks,'all_pass':all(c['pass_'] for c in checks),
    'scope':'actual controller code; physical parameters are external software, not Newton native PD gains'}
(OUT/'packetpd_support.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
if not report['all_pass']:raise RuntimeError('PacketPd verification failed')
