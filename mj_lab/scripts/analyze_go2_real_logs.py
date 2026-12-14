"""Summarize Go2 SDK telemetry and cross-validate a delayed PD model by run."""

from __future__ import annotations

import argparse
import csv
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter


LEGS = ('FL', 'FR', 'RL', 'RR')
JOINTS = tuple(f'{leg}_{joint}' for leg in LEGS for joint in ('hip', 'thigh', 'calf'))
PD_GROUPS = {
    'front_hip_thigh': [0, 1, 3, 4],
    'rear_hip': [6, 9],
    'rear_thigh': [7, 10],
    'front_calf': [2, 5],
    'rear_calf': [8, 11],
}


def load_log(path):
    with gzip.open(path, 'rt') as source:
        reader = csv.reader(source)
        columns = next(reader)
        data = np.array(list(reader))
    log = {name: data[:, i] if name in ('state', 'phase') else data[:, i].astype(float)
           for i, name in enumerate(columns)}
    if np.any(np.diff(log['t']) <= 0):
        raise ValueError(f'{path.name} has non-increasing timestamps')
    return log


def columns(log, prefix, names):
    return np.column_stack([log[prefix + name] for name in names])


def gravity(log):
    if 'gravity_x' in log:
        return columns(log, 'gravity_', 'xyz')
    prefix = 'quat_' if 'quat_w' in log else 'q'
    w, x, y, z = columns(log, prefix, 'wxyz').T
    return np.column_stack((2*(w*y-z*x), -2*(y*z+w*x), -1+2*(x*x+y*y)))


def pitch_deg(log):
    return np.degrees(np.arcsin(np.clip(-gravity(log)[:, 0], -1, 1)))


def first_time(t, mask):
    indices = np.flatnonzero(mask)
    return float(t[indices[0]]) if len(indices) else None


def summary(log):
    t = log['t']
    dt = np.diff(t)
    weights = np.r_[dt, 0.0]
    pitch = pitch_deg(log)
    lateral_gravity = np.degrees(np.arcsin(np.clip(np.abs(gravity(log)[:, 1]), 0, 1)))
    stand = log.get('cmd_mode', log.get('cmd_stand_active', np.zeros(len(t)))) == 1
    ready = log.get('cmd_ever_ready', np.zeros(len(t))) == 1
    stand_at, ready_at = first_time(t, stand), first_time(t, ready)
    result = dict(
        rows=len(t), duration_s=float(t[-1]-t[0]), stand_at_s=stand_at, ready_at_s=ready_at,
        stand_to_ready_s=ready_at-stand_at if ready_at is not None and stand_at is not None else None,
        dt_p50_ms=float(np.median(dt)*1000), dt_p95_ms=float(np.quantile(dt,.95)*1000),
        dt_max_ms=float(dt.max()*1000), max_pitch_deg=float(pitch.max()),
        max_lateral_gravity_deg=float(lateral_gravity.max()), seconds_pitch_over_70=float(weights[pitch >= 70].sum()),
    )
    if 'phase' in log and np.any((log['phase'] == 'policy') & stand):
        mask = (log['phase'] == 'policy') & stand
        err = log['q_target_RR_thigh'][mask] - log['q_RR_thigh'][mask]
        result['rr_thigh_error_rms_rad'] = float(np.sqrt(np.mean(err**2)))
        result['rr_thigh_error_p95_rad'] = float(np.quantile(np.abs(err),.95))
    if 'state' in log:
        is_policy = log['state'] == 'POLICY'
        burst = log['clap_burst_active'] == 1
        in_stand = is_policy & stand
        zero_command = np.max(np.abs(columns(log, 'cmd_', ('vx', 'vy', 'wz'))), axis=1) < 1e-6
        stationary = in_stand & ready & (pitch >= 70) & zero_command
        rear = (log['contact_RL'] == 1) & (log['contact_RR'] == 1)
        fronts_clear = (log['contact_FL'] == 0) & (log['contact_FR'] == 0)
        xy = np.hypot(log['hv_fwd'],log['hv_lat'])
        quiet = (xy < .12) & (np.abs(log['hv_wz']) < .25)
        result.update(
            clap_requested=bool(np.any(log['clap_requested'] == 1)),
            clap_enabled=bool(np.any(log['clap_enabled'] == 1)),
            clap_alpha_max=float(np.nanmax(log['clap_alpha'])),
            clap_contact_count=int(np.nanmax(log['clap_contacts'])), clap_burst_s=float(weights[burst].sum()),
            clap_stable_max_s=float(np.nanmax(log['clap_stable'])),
            cmd_vx_min=float(np.nanmin(log['cmd_vx'])), cmd_vx_max=float(np.nanmax(log['cmd_vx'])),
            command_still_upright_s=float(weights[stationary].sum()),
        )
        if np.any(stationary):
            for name, condition in (('rear_both', rear), ('fronts_clear', fronts_clear), ('quiet', quiet)):
                result[f'command_still_{name}_pct'] = float(100 * weights[stationary & condition].sum() / weights[stationary].sum())
        if np.any(burst):
            gyro = columns(log, 'gyro_', 'xyz')
            result.update(
                burst_start_s=first_time(t, burst), burst_stable_max_s=float(np.nanmax(log['clap_stable'][burst])),
                burst_xy_speed_est_median=float(np.median(xy[burst])),
                burst_yaw_speed_est_median=float(np.median(np.abs(log['hv_wz'][burst]))),
                burst_gyro_norm_median_rad_s=float(np.median(np.linalg.norm(gyro[burst],axis=1))),
                burst_quiet_pct=float(100 * weights[burst & quiet].sum() / weights[burst].sum()),
                burst_both_rear_pct=float(100 * weights[burst & rear].sum() / weights[burst].sum()),
                burst_front_gap_min_m=float(np.nanmin(log['front_gap'][burst])),
            )
        fixed = log['state'] == 'FIXSTAND'
        if np.any(fixed):
            settled = fixed & (t >= t[fixed][-1]-.36)
            error = columns(log, 'q_', JOINTS) - columns(log, 'q_target_', JOINTS)
            result['fixed_stand_q_minus_target_rad'] = dict(zip(JOINTS, np.median(error[settled], axis=0).tolist()))
        damp = np.flatnonzero(log['state'] == 'DAMPING')
        if len(damp) and damp[0] > 0:
            last = damp[0]-1
            down = first_time(t, (np.nan_to_num(log['keys']).astype(int) & (1 << 14)) != 0)
            result.update(
                damping_at_s=float(t[damp[0]]), damping_keys=int(log['keys'][damp[0]]),
                pre_damping_pitch_deg=float(pitch[last]),
                down_to_damping_s=float(t[damp[0]]-down) if down is not None else None,
            )
            for field, key in (('est_base_z', 'pre_damping_est_base_z_m'), ('cmd_progress', 'pre_damping_progress')):
                value = log[field][last]
                if np.isfinite(value):
                    result[key] = float(value)
    return result


def trial_pd_grid(log):
    """Resample state linearly and retain zero-order-held target and gain updates."""
    t = log['t']
    active = ((log['state'] == 'POLICY') & (log['policy_weight'] >= .999)
              & (log['kp_scale'] == 1) & (log['kd_scale'] == 1))
    ts = np.arange(t[0]-.10, t[-1]+.002, .001)
    held = (np.searchsorted(t, ts, side='right')-1).clip(0)
    q, dq = (np.column_stack([np.interp(ts, t, log[f'{prefix}_{joint}']) for joint in JOINTS])
             for prefix in ('q', 'dq'))
    return ts, t[active], q, dq, columns(log, 'q_target_', JOINTS)[held], columns(log, 'tau_est_', JOINTS)[active]


def filter_signal(signal, time_constant_ms):
    if time_constant_ms == 0:
        return signal
    memory = np.exp(-1/time_constant_ms)
    return lfilter([1-memory], [1,-memory], signal, axis=0)


def sample_signal(time_grid, signal, obs_time):
    return np.column_stack([np.interp(obs_time, time_grid, col) for col in signal.T])


def pd_inputs(grid, lag_ms):
    ts, _, q, dq, target, _ = grid
    index = (np.arange(len(ts))-lag_ms).clip(0)
    return target[index]-q, -dq


def pd_predict(grid, lag_ms, filter_ms, kp, kd, limit):
    ts, observed_at, _, _, _, _ = grid
    x, v = pd_inputs(grid, lag_ms)
    torque = np.clip(kp*x + kd*v, -limit, limit)
    return sample_signal(ts, filter_signal(torque, filter_ms), observed_at)


def fit_gains(grids, lag_ms, filter_ms, nominal_kp, nominal_kd, limit):
    samples = []
    for grid in grids:
        ts, observed_at, _, _, _, torque = grid
        x, v = (sample_signal(ts, filter_signal(s, filter_ms), observed_at) for s in pd_inputs(grid, lag_ms))
        valid = (np.abs(torque) < .70*limit) & (np.abs(x*nominal_kp + v*nominal_kd) < .70*limit)
        samples.append((x,v,torque,valid))
    x, v, target, valid = (np.concatenate(arrays) for arrays in zip(*samples))
    kp, kd = nominal_kp.copy(), nominal_kd.copy()
    for group in PD_GROUPS.values():
        mask = valid[:, group]
        design = np.column_stack((x[:, group][mask], v[:, group][mask]))
        truth = target[:, group][mask]
        gain = np.linalg.lstsq(design, truth, rcond=None)[0]
        for _ in range(5):
            residual = np.abs(design @ gain - truth)
            weight = np.sqrt(np.minimum(1., .7/np.maximum(residual, 1e-9)))
            gain = np.linalg.lstsq(design*weight[:, None], truth*weight, rcond=None)[0]
        kp[group], kd[group] = gain
    return kp, kd


def identify_pd(runs, cfg):
    if len(runs) < 2:
        raise ValueError('Actuator fitting needs at least two clap launcher logs for run-level validation')
    names = list(runs)
    grids = [trial_pd_grid(data) for data in runs.values()]
    kp, kd, limit = (np.asarray(cfg['robot'][key]) for key in ('joint_kp','joint_kd','torque_limit'))
    candidates = [(0,0), *product(range(1,21), range(7))]
    loss = np.array([[np.mean((pd_predict(g,a,b,kp,kd,limit)-g[-1])**2) for a,b in candidates] for g in grids])
    cv = []
    no_filter = [i for i, (_,filt) in enumerate(candidates) if filt == 0]
    for k, grid in enumerate(grids):
        train = np.arange(len(grids)) != k
        mean_loss = loss[train].mean(axis=0)
        delayed = min(no_filter, key=lambda i: mean_loss[i])
        filtered = int(mean_loss.argmin())
        lag, decay = candidates[filtered]
        p, d = fit_gains([g for i,g in enumerate(grids) if train[i]],lag,decay,kp,kd,limit)
        updated = pd_predict(grid,lag,decay,p,d,limit)
        cv.append(dict(file=names[k], n_rows=len(grid[-1]), delay_only_ms=candidates[delayed][0],
                       target_delay_ms=lag, torque_filter_ms=decay,
                       zero_delay_rmse_nm=float(np.sqrt(loss[k,0])),
                       delay_only_rmse_nm=float(np.sqrt(loss[k,delayed])),
                       delay_filter_rmse_nm=float(np.sqrt(loss[k,filtered])),
                       delay_filter_gains_rmse_nm=float(np.sqrt(np.mean((updated-grid[-1])**2)))))
    best = int(loss.mean(axis=0).argmin())
    lag, decay = candidates[best]
    p, d = fit_gains(grids,lag,decay,kp,kd,limit)
    torque = np.concatenate([g[-1] for g in grids])
    return dict(
        samples=int(len(torque)), target_delay_ms=lag, torque_filter_ms=decay,
        joint_order=list(JOINTS), nominal_kp=kp.tolist(), nominal_kd=kd.tolist(), fitted_kp=p.tolist(), fitted_kd=d.tolist(),
        median_held_out_rmse_nm={key: float(np.median([row[key] for row in cv])) for key in cv[0] if key.endswith('_rmse_nm')},
        abs_torque_p99_nm=np.quantile(np.abs(torque),.99,axis=0).tolist(),
        nominal_torque_limit_nm=limit.tolist(),
        pct_abs_tau_est_above_nominal_limit=(100*np.mean(np.abs(torque)>limit,axis=0)).tolist(),
        cross_validation=cv,
    )


def make_figure(logs, metrics, pd, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.8,8.2), layout='constrained')
    ax = axes[0,0]
    for name, log in logs.items():
        if name.startswith('from_lying_run'):
            start = metrics[name]['stand_at_s']
            is_policy = log['phase'] == 'policy'
            ax.plot(log['t'][is_policy]-start,pitch_deg(log)[is_policy],label=name.removesuffix('.csv.gz').replace('from_lying_',''))
    ax.axhline(70, color='.55', ls=':', lw=1)
    ax.set(xlim=(-.3,8.6),xlabel='Time from stand request [s]',ylabel='IMU pitch [deg]',title='Dec 8 · SAC++ standing trials')
    ax.legend(ncol=3, fontsize=8)

    ax = axes[0,1]
    name = next((name for name,row in metrics.items() if row.get('clap_burst_s', 0) > 0), None)
    if name is None:
        ax.set_axis_off()
    else:
        log, row = logs[name], metrics[name]
        t = log['t']-row['burst_start_s']
        window = (t>=-.24) & (t<=row['clap_burst_s']+.30)
        gate = pd['clap_ready_hold_s']
        ax.axvspan(0,row['clap_burst_s'],color='#dfe7ec')
        ax.plot(t[window],log['clap_stable'][window], label='Accumulated quiet support',color='#006e79')
        ax.axhline(gate, color='#a04934', ls='--', label=f'{gate:.2f} s gate')
        ax.set(xlabel='Time from accepted clap request [s]', ylabel='Stable duration [s]',
               ylim=(-.01,max(gate,float(np.nanmax(log['clap_stable'][window])))+.04), title='Clap stability gate during a real request')
        ax.legend(loc='center right',fontsize=8)

    ax = axes[1,0]
    labels = ('Zero delay','Delay only','Delay + filter','Delay + filter + gain fit')
    keys = ('zero_delay_rmse_nm','delay_only_rmse_nm','delay_filter_rmse_nm','delay_filter_gains_rmse_nm')
    data = [[row[key] for row in pd['cross_validation']] for key in keys]
    for values in zip(*data):
        ax.plot(range(len(labels)), values, color='#83a8ac', alpha=.62, lw=1)
    ax.plot(range(len(labels)), np.median(data,axis=1), color='#006e79', marker='o', lw=2.5, label='Run median')
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel='Held-out torque RMSE [N·m]', title='Dec 9 · Leave-one-run-out actuator replay')
    ax.tick_params(axis='x',labelrotation=10)
    ax.legend(fontsize=8)

    ax = axes[1,1]
    ratio = np.array([np.array(pd[f'fitted_{gain}'])/pd[f'nominal_{gain}'] for gain in ('kp','kd')])
    x = np.arange(len(PD_GROUPS))
    for off, label, values in zip((-.17,.17),('$K_p$','$K_d$'),ratio):
        ax.bar(x+off, [values[indices[0]] for indices in PD_GROUPS.values()],width=.3,label=label)
    ax.axhline(1.,color='black',lw=1,ls=':')
    ax.set(xticks=x,xticklabels=('Front hip/thigh','Rear hip','Rear thigh','Front calf','Rear calf'),
           ylabel='Fit / current training gain',ylim=(0,1.22),title='Gain fit with delayed target and torque filter')
    ax.tick_params(axis='x',labelrotation=10)
    ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(axis='y', alpha=.24)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--config', required=True, type=Path, help='Exported Go2 policy config')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    paths = sorted(args.dataset.rglob('*.csv.gz'))
    if not paths or len({p.name for p in paths}) != len(paths):
        parser.error('The dataset must contain .csv.gz logs with unique filenames')
    logs = {p.name:load_log(p) for p in paths}
    records = {name:summary(log) for name,log in logs.items()}
    manifest_path = next(iter(sorted(args.dataset.rglob('RUNS.csv'))), None)
    run_notes = {}
    if manifest_path is not None:
        with manifest_path.open() as source:
            run_notes = {row['file']: row for row in csv.DictReader(source)}
        for name, row in records.items():
            row.update({key:run_notes[name][key] for key in ('date','controller','policy','settings','outcome') if name in run_notes})
    cfg = json.loads(args.config.read_text())
    pd = identify_pd({name:log for name,log in logs.items() if 'clap_burst_active' in log}, cfg)
    pd['clap_ready_hold_s'] = cfg['stand']['ready_hold_s']
    result = dict(log_count=len(logs), row_count=sum(row['rows'] for row in records.values()),
                  logged_seconds=sum(row['duration_s'] for row in records.values()),
                  listed_runs_without_log=[row for name,row in run_notes.items() if name not in logs],
                  pd_fit=pd, runs=[dict(file=name,**row) for name,row in records.items()])
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'go2_real_analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    csv_rows = [row.copy() for row in result['runs']]
    for row in csv_rows:
        error = row.pop('fixed_stand_q_minus_target_rad', {})
        row.update({f'fixed_stand_error_{joint}_rad': value for joint,value in error.items()})
    with (args.out/'go2_real_runs.csv').open('w',newline='') as dest:
        fields = list(dict.fromkeys(key for row in csv_rows for key in row))
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    make_figure(logs,records,pd,args.out/'go2_real_analysis.png')


if __name__=='__main__':
    main()
