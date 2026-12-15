"""Small shared helpers for policy transfer evaluation."""
import csv
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

OUT = REPO/'artifacts/benchmark_3sim'


def finish(engine, rows, metadata, seconds, caveats):
    name=engine+'_flat_s2_20000'
    with (OUT/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    last=rows[-1]
    failure=next((r for r in rows if r['tilt']>0.6 or r['q_min']<-.77 or r['q_max']>.07),None)
    summary=dict(engine=engine,policy=metadata,requested_seconds=seconds,
        actual_seconds=last['time'],survived=failure is None and last['time']>=seconds-1e-6,
        termination=None if failure is None else {'time':failure['time'],'tilt':failure['tilt'],'q_min':failure['q_min'],'q_max':failure['q_max']},
        planar_drift_m=math.hypot(last['x']-rows[0]['x'],last['y']-rows[0]['y']),
        max_tilt_deg=math.degrees(max(r['tilt'] for r in rows)),final=last,caveats=caveats)
    (OUT/(name+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def row(time,pos,gravity,q,vel,action):
    return dict(time=time,x=float(pos[0]),y=float(pos[1]),z=float(pos[2]),
        tilt=math.acos(max(-1,min(1,-float(gravity[2])))),q_min=min(q[:2]),q_max=max(q[:2]),
        left_sh=q[0],right_sh=q[1],left_wheel_vel=vel[2],right_wheel_vel=vel[3],
        action_l_sh=action[0],action_r_sh=action[1],action_l_wh=action[2],action_r_wh=action[3])


def failed(r):
    return r['tilt']>.6 or r['q_min']<-.77 or r['q_max']>.07
