"""Plot the saved zero-command transfer trajectories."""
import csv
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from transfer_common import OUT

fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
for name,label in [('physx','IsaacLab / PhysX'),('isaaclab3_kamino','IsaacLab3 / Kamino'),('kamino','Native Kamino (diagnostic)')]:
    path=OUT/(name+'_flat_s2_20000.csv')
    if not path.exists():continue
    with path.open() as f:rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    t=[r['time'] for r in rows]
    x0,y0=rows[0]['x'],rows[0]['y']
    axes[0].plot(t,[math.hypot(r['x']-x0,r['y']-y0) for r in rows],label=label)
    axes[1].plot(t,[math.degrees(r['tilt']) for r in rows])
    axes[2].plot(t,[(r['left_wheel_vel']+r['right_wheel_vel'])/2 for r in rows])
for ax,y in zip(axes,['Planar displacement (m)','Tilt (deg)','Mean wheel velocity (rad/s)']):
    ax.set_ylabel(y);ax.grid(alpha=.3)
axes[0].legend();axes[2].set_xlabel('Simulation time (s)')
fig.suptitle('flat_s2_20000 — zero command, existing USD, no retraining')
fig.tight_layout()
fig.savefig(OUT/'flat_s2_transfer.png',dpi=160)
print(OUT/'flat_s2_transfer.png')
