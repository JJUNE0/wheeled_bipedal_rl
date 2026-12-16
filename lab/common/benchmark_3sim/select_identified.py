"""Checkpoint selection in the unchanged deployed SDK identified MuJoCo evaluator."""

import argparse
import copy
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = Path("/home/cocel/Desktop/bjy/wheeled_bipedal_rl")
OUT = ROOT / "artifacts/benchmark_3sim/identified_search"
sys.path[:0] = [str(ROOT / "lab/common/sacpp"), str(RUNTIME)]

SCENARIOS = [
    ("stand", 0.0, 0.0),
    ("forward", 0.3, 0.0),
    ("reverse", -0.3, 0.0),
    ("fast", 0.55, 0.0),
    ("yaw_left", 0.0, 0.8),
    ("yaw_right", 0.0, -0.8),
    ("arc_left", 0.3, 0.7),
    ("arc_right", 0.3, -0.7),
]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def export():
    import numpy as np
    import onnxruntime as ort
    import torch
    import yaml
    from sacpp.networks.actors import ReportActor

    torch.set_num_threads(1)
    template = yaml.safe_load(
        (RUNTIME / "sim2real/flamingo_light/configs/flat_s2_20k.yaml").read_text()
    )

    class Fused(torch.nn.Module):
        def __init__(self, saved):
            super().__init__()
            weights = saved["actor_state_dict"]
            keys = sorted(
                (k for k in weights if k.startswith("net.") and k.endswith(".weight")),
                key=lambda k: int(k.split(".")[1]),
            )
            self.actor = ReportActor(
                69, 4, dims=tuple(weights[k].shape[0] for k in keys)
            )
            self.actor.load_state_dict(weights)
            self.register_buffer("mean", saved["obs_normalizer_state"]["_mean"])
            self.register_buffer("std", saved["obs_normalizer_state"]["_std"])

        def forward(self, x):
            return self.actor((x - self.mean) / (self.std + 0.01))

    groups = {
        "mjlab_s1": RUNTIME
        / "mj_lab/logs/sacpp/mjlab_flamingo_v73_flat__flamingo_v73_flat_s1__42",
        "mjlab_s2": RUNTIME
        / "mj_lab/logs/sacpp/mjlab_flamingo_v73_flat__flamingo_v73_flat_s2__42",
        **{
            b: ROOT
            / f"lab/logs/sacpp/{b}_flamingo_chn4_flat__flat_s2_matched_critic75_v2__42"
            for b in ("newton", "physx")
        },
    }
    candidates = []
    for family, folder in groups.items():
        for checkpoint in sorted(folder.glob("*.pt")):
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            step = int(saved["global_step"])
            ident = f"{family}_{step}"
            model = Fused(saved).eval()
            onnx = OUT / (ident + ".onnx")
            torch.onnx.export(
                model,
                (torch.zeros(1, 69),),
                str(onnx),
                input_names=["obs"],
                output_names=["action"],
                opset_version=17,
                dynamo=False,
            )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(onnx), opts, providers=["CPUExecutionProvider"]
            )
            x = torch.randn(32, 69) * 3
            with torch.no_grad():
                expected = model(x).numpy()
            actual = np.concatenate(
                [session.run(None, {"obs": row[None]})[0] for row in x.numpy()]
            )
            error = float(abs(expected - actual).max())
            if error > 1e-4:
                raise RuntimeError((ident, error))
            cfg = copy.deepcopy(template)
            cfg["policy"]["onnx"] = str(onnx)
            cfg["policy"]["sha256"] = hashlib.sha256(onnx.read_bytes()).hexdigest()
            config = OUT / (ident + ".yaml")
            config.write_text(yaml.safe_dump(cfg, sort_keys=False))
            candidates.append(
                {
                    "id": ident,
                    "family": family,
                    "step": step,
                    "checkpoint": str(checkpoint),
                    "config": str(config),
                    "export_max_error": error,
                }
            )
            print("EXPORTED", ident, error, flush=True)
    candidates.append(
        {
            "id": "deployed_flat_s2_20000",
            "family": "deployed",
            "step": 20000,
            "config": str(RUNTIME / "sim2real/flamingo_light/configs/flat_s2_20k.yaml"),
        }
    )
    dump(OUT / "candidates.json", candidates)


def evaluate(job):
    import numpy as np
    import onnxruntime as ort
    from sdk.flamingo_light.f4_light_sdk.extensions import RampedPolicy, load_config
    from sdk.flamingo_light.f4_light_sdk.extensions import policy as pm
    from sim2sim.flamingo_light.run_sim import check_observation, make_robot

    class Network:
        def __init__(self, path):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.s = ort.InferenceSession(
                str(path), opts, providers=["CPUExecutionProvider"]
            )
            self.key = self.s.get_inputs()[0].name

        def inference(self, state):
            return self.s.run(None, {self.key: np.asarray([state], np.float32)})[0][
                0
            ].tolist()

    pm._load_mlp_policy = Network
    candidate, seeds, stage = job
    cfg = load_config(candidate["config"])
    policy = RampedPolicy(cfg)
    robot = make_robot(cfg, physics="identified")
    env = robot.env
    dt = env.control_dt
    trials = []
    try:
        for seed in seeds:
            for scenario, vx, wz in SCENARIOS:
                robot.reset()
                policy.reset()
                if seed:
                    rng = np.random.default_rng(seed)
                    pitch = rng.uniform(-0.035, 0.035)
                    yaw = rng.uniform(-0.4, 0.4)
                    env.data.qpos[3:7] = [
                        math.cos(yaw / 2) * math.cos(pitch / 2),
                        -math.sin(yaw / 2) * math.sin(pitch / 2),
                        math.cos(yaw / 2) * math.sin(pitch / 2),
                        math.sin(yaw / 2) * math.cos(pitch / 2),
                    ]
                    env.data.qvel[:2] = rng.uniform(-0.05, 0.05, 2)
                    env.data.qvel[3:6] = rng.uniform(-0.05, 0.05, 3)
                    env.mujoco.mj_forward(env.model, env.data)
                duration = 30.0 if scenario == "stand" else 20.0
                track = []
                stop = []
                wheel = []
                pitchrate = []
                failed = None
                origin = None
                stop_origin = None
                peak = 0.0
                for i in range(round(duration / dt)):
                    t = i * dt
                    moving = scenario != "stand" and 2 <= t < 10
                    desired = [vx, 0.0, wz] if moving else [0.0, 0.0, 0.0]
                    try:
                        obs = robot.get_obs()
                        tilt = check_observation(obs, cfg["safety"], env.data.time)
                        if max(obs["dof_pos"]) > 0.07:
                            raise RuntimeError("shoulder upper limit")
                        peak = max(peak, tilt)
                        rotation = env.data.xmat[env.base_body_id].reshape(3, 3)
                        heading = rotation[:2, 0]
                        heading = heading / np.linalg.norm(heading)
                        actual_vx = float(env.base_lin_vel()[:2] @ heading)
                        actual_wz = float(obs["ang_vel"][2])
                        targets = policy.step(obs, desired)
                        if moving and t >= 3:
                            track.append(
                                [
                                    actual_vx - policy.velocity[0],
                                    actual_wz - policy.velocity[1],
                                ]
                            )
                        if scenario == "stand" and t >= 5:
                            if origin is None:
                                origin = env.base_pos()[:2].copy()
                            wheel.append(0.076 * sum(obs["dof_vel"][2:]) / 2)
                            pitchrate.append(obs["ang_vel"][1])
                        if scenario != "stand" and t >= 10:
                            if stop_origin is None:
                                stop_origin = env.base_pos()[:2].copy()
                            stop.append([actual_vx, actual_wz])
                        robot.do_action(targets)
                        if not np.isfinite(env.data.qpos).all():
                            raise RuntimeError("nonfinite state")
                    except (RuntimeError, ValueError) as e:
                        failed = str(e)
                        break
                row = {
                    "seed": seed,
                    "scenario": scenario,
                    "failed": failed,
                    "elapsed_s": float(env.data.time),
                    "peak_tilt_rad": peak,
                }
                if track:
                    row["vx_rmse"] = float(
                        np.sqrt(np.mean(np.square(np.array(track)[:, 0])))
                    )
                    row["wz_rmse"] = float(
                        np.sqrt(np.mean(np.square(np.array(track)[:, 1])))
                    )
                if wheel:
                    row.update(
                        stand_drift=float(np.linalg.norm(env.base_pos()[:2] - origin)),
                        wheel_std=float(np.std(wheel)),
                        pitch_std=float(np.std(pitchrate)),
                    )
                if stop:
                    bad = np.flatnonzero(
                        (np.abs(np.array(stop)[:, 0]) > 0.05)
                        | (np.abs(np.array(stop)[:, 1]) > 0.15)
                    )
                    settled = int(bad[-1] + 1) if len(bad) else 0
                    row.update(
                        settle_s=settled * dt if len(stop) - settled >= 50 else 10.0,
                        stop_displacement=float(
                            np.linalg.norm(env.base_pos()[:2] - stop_origin)
                        ),
                    )
                trials.append(row)
    finally:
        robot.finish()

    def avg(key, default):
        values = [r[key] for r in trials if key in r]
        return float(np.mean(values)) if values else default

    metrics = {
        k: avg(k, d)
        for k, d in [
            ("vx_rmse", 1.0),
            ("wz_rmse", 2.0),
            ("stand_drift", 10.0),
            ("wheel_std", 1.0),
            ("pitch_std", 5.0),
            ("settle_s", 10.0),
            ("stop_displacement", 10.0),
        ]
    }
    score = (
        0.35 * metrics["vx_rmse"] / 0.1
        + 0.20 * metrics["wz_rmse"] / 0.2
        + 0.20 * metrics["stand_drift"] / 0.05
        + 0.10 * metrics["wheel_std"] / 0.02
        + 0.10 * metrics["settle_s"] / 2
        + 0.05 * metrics["stop_displacement"] / 0.1
    )
    result = dict(
        **candidate,
        stage=stage,
        trial_count=len(trials),
        failures=sum(bool(r["failed"]) for r in trials),
        score=score,
        metrics=metrics,
        trials=trials,
    )
    dump(OUT / (stage + "_" + candidate["id"] + ".json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["export", "screen", "refine"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "export":
        return export()
    candidates = json.loads((OUT / "candidates.json").read_text())
    if args.stage == "refine":
        rows = json.loads((OUT / "screen_ranking.json").read_text())
        selected = {r["id"] for r in rows[:8]}
        for family in ["mjlab_s1", "mjlab_s2", "newton", "physx", "deployed"]:
            selected.update(
                r["id"] for r in [r for r in rows if r["family"] == family][:2]
            )
        candidates = [r for r in candidates if r["id"] in selected]
    seeds = [0] if args.stage == "screen" else [0, 1, 2, 3, 4]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(evaluate, [(c, seeds, args.stage) for c in candidates]):
            rows.append(row)
            print(
                "EVALUATED",
                row["id"],
                "fail",
                row["failures"],
                "score",
                round(row["score"], 4),
                flush=True,
            )
    rows.sort(key=lambda r: (r["failures"], r["score"]))
    dump(OUT / (args.stage + "_ranking.json"), rows)
    print(
        "TOP",
        [(r["id"], r["failures"], round(r["score"], 4)) for r in rows[:8]],
        flush=True,
    )


if __name__ == "__main__":
    main()
