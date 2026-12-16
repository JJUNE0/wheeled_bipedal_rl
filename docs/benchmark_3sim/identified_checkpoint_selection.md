# Identified sim2sim checkpoint selection — 2026-12-16

The selected balanced flat-ground policy remains **mjlab flat_s2_20000.onnx**.
This is a measured selection in the fixed `identified` profile, not a ranking
of training returns or a hardware validation.

We screened 48 saved checkpoints (12 each from mjlab flat_s1, mjlab flat_s2,
Newton/Kamino and PhysX) plus the existing deployed ONNX. The deployed ONNX
and the re-exported mjlab_s2_20000 give identical evaluation results.
All 48 exports fuse the saved observation normalizer and deterministic actor;
32 random input vectors per export passed PyTorch/ONNX comparison at <1e-4.

The 8 best screening candidates plus the top 2 per family/deployed reference
were refined: 14 candidates, 8 scenarios, 5 initial conditions = 560 trials.
The search covers stored checkpoints; untested policies and custom objective
weights can lead to different choices.

## Common evaluator

All policies run through the original SDK RampedPolicy/ObservationHistory and
MujocoRobot/PacketPd, with the unchanged standalone identified MuJoCo 3.2.7
model. Physics 200 Hz, control 50 Hz, 5 ms delay, v73 XML, 3.5 kg base payload,
shoulder 81.5/1.12 PD, armature .04, friction 2, damping .45, 4-Q Back-EMF 1.65.
Ground-truth velocity is used for metrics only; SDK policy lin_vel remains zero.
No controller/physics parameters were tuned per policy.

Scenarios: 30 s stand (measure last 25 s), then independent 20 s trials for
forward .3, reverse -.3, fast .55 m/s, yaw +/- .8 rad/s, and arcs with vx .3,
yaw +/- .7 rad/s. Moving trials stand for 2 s, move until 10 s, then brake.
Tracking errors use t=3..10 s; settling requires |vx|<=.05 m/s and |yaw|<=.15
rad/s for the final second with no later excursion (10 s if not settled).
Stop displacement includes braking travel over t=10..20 s.

Initial conditions: nominal, plus seeds 1..4 with pitch +/- .035 rad, yaw
+/- .4 rad, planar velocity +/- .05 m/s and angular velocity +/- .05 rad/s.
Mechanical values are fixed. Trials fail at tilt>.6 rad, shoulder outside
[-.77,.07] rad or nonfinite state. All 14 refined candidates pass 40/40 trials;
passing safety alone does not establish successful station keeping.

Candidates rank by safety failure count then lower composite score:
`.35*vx_RMSE/.1 + .20*yaw_RMSE/.2 + .20*stand_drift/.05 +
.10*wheel_speed_std/.02 + .10*settle_s/2 + .05*stop_displacement/.1`.
This favors a balance of tracking, standstill and braking. Reported errors
are means across initial conditions and scenarios, not an optimized task reward.

## Best checkpoint from each family

| Family | Checkpoint | vx RMSE (m/s) | yaw RMSE (rad/s) | Stand drift (m) | Wheel speed std (m/s) | Settle (s) | Stop displacement (m) | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mjlab_s2 | 20000 | 0.0599 | 0.1967 | 0.0486 | 0.0380 | 5.677 | 0.0674 | 1.1084 |
| mjlab_s1 | 22500 | 0.0373 | 0.1589 | 0.0358 | 0.1870 | 8.891 | 0.0887 | 1.8565 |
| newton | 7500 | 0.1258 | 0.1586 | 1.9673 | 0.0404 | 10.000 | 0.7339 | 9.5369 |
| physx | 12500 | 0.2814 | 0.1519 | 5.9714 | 0.0013 | 10.000 | 2.3871 | 26.7222 |

The S1 checkpoint tracks velocity more closely, but its standstill wheel-speed
oscillation is about five times the selected S2 policy's. S2 is the winner for
the declared balanced objective. Newton/PhysX have substantial zero-command
drift in identified despite successful source-simulator training. Asset/frame,
contact and dynamics discrepancies remain possible causes; this evaluation
does not isolate them.

The selected policy still has weaknesses: nominal fast .55 m/s tracking RMSE
is .177 m/s, and it does not remain inside the combined stop band for the last
second of that scenario. Its aggregate settling time is 5.68 s. A best policy
in this candidate set is not a claim that all deployment requirements are met.

## Artifacts and reproduction

Results are under `artifacts/benchmark_3sim/identified_search/` (Git ignored):
`protocol.json` (settings/source hashes), candidates.json, full per-trial JSON,
`screen_ranking.csv`, `refine_ranking.csv`, and `best_identified.{onnx,yaml,json}`.
The winning ONNX is an unchanged copy of the existing deployed model, hash
`b08a3e4cecbc3cde83e4fb89b5926e2663d0738eebb5d7a5ad74628ff8084c02`.
Original checkout/configurations remain read-only.

```bash
/home/cocel/IsaacLab3/.venv/bin/python lab/common/benchmark_3sim/select_identified.py export
/home/cocel/anaconda3/envs/sdk/bin/python lab/common/benchmark_3sim/select_identified.py screen
/home/cocel/anaconda3/envs/sdk/bin/python lab/common/benchmark_3sim/select_identified.py refine

# Standard identified evaluator for the selected deployable policy
cd /home/cocel/Desktop/bjy/wheeled_bipedal_rl
/home/cocel/anaconda3/envs/sdk/bin/python -m sim2sim.flamingo_light.evaluate --config /home/cocel/orca/workspaces/wheeled_bipedal_rl/cory/artifacts/benchmark_3sim/identified_search/best_identified.yaml --physics identified
```

## Stock evaluator cross-check

The selected artifact also passed the unchanged `sim2sim.flamingo_light.evaluate`
CLI with its defaults (45 s stand, 10 s warmup, forward .3 m/s): wheel-speed std
0.03693 m/s, pitch-rate std 0.07969 rad/s, endpoint displacement 0.000564 m,
forward RMSE 0.07409 m/s, settling 8.10 s. This uses different measurement
windows from the selection suite. Endpoint displacement can cancel over an
oscillation cycle; the small endpoint value does not mean there is no movement.
The nonzero wheel-speed/pitch-rate standard deviations remain relevant. See
`canonical_best.csv` for the raw stock-evaluator result.
