"""Train Newton then PhysX, one process at a time, using saved mjlab hyperparameters."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "lab/configs/mjlab_flat_s2_training.json"
PYTHONS = {
    "newton": "/home/cocel/IsaacLab3/.venv/bin/python",
    "physx": "/home/cocel/anaconda3/envs/env_isaaclab/bin/python",
}


def command(backend, profile):
    cmd = [PYTHONS[backend], "-u", "lab/train_sacpp.py", "--backend", backend]
    values = {
        **profile["args"],
        **{"sacppmh_" + k: v for k, v in profile["sacppmh"].items()},
        **profile["execution_overrides"],
        "exp_name": "flat_s2_matched_critic75_v2",
    }
    for name, value in values.items():
        if isinstance(value, bool):
            cmd.append("--" + ("" if value else "no_") + name)
        else:
            cmd.extend(["--" + name, str(value)])
    if backend == "physx":
        cmd = [
            "/bin/bash",
            "-c",
            "source /home/cocel/IsaacSim/setup_conda_env.sh\n"
            "export PYTHONPATH=/home/cocel/IsaacLab/source/isaaclab:$PYTHONPATH\n"
            "exec " + shlex.join(cmd),
        ]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends", nargs="+", choices=tuple(PYTHONS), default=["newton", "physx"]
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    profile = json.loads(PROFILE.read_text())
    if args.dry_run:
        for backend in args.backends:
            print(shlex.join(command(backend, profile)))
        return
    logs = ROOT / "lab/logs"
    logs.mkdir(exist_ok=True)
    with (logs / "sequential.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for backend in args.backends:
            folder = logs / f"train_{backend}_seed42"
            state = folder / "run_status.json"
            if json.loads(state.read_text())["status"] != "queued":
                raise RuntimeError(
                    f"{backend} is not queued; refusing to overwrite a run"
                )
            env = dict(os.environ, BENCH_OUT=str(folder))
            cmd = command(backend, profile)
            (folder / "launch.json").write_text(
                json.dumps({"command": cmd, "profile": profile}, indent=2) + "\n"
            )
            print(
                f"Starting {backend}; remaining jobs wait for successful completion",
                flush=True,
            )
            with (folder / "train.log").open("w") as log:
                child = subprocess.Popen(
                    cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                (folder / "pid").write_text(str(child.pid) + "\n")
                state.write_text(
                    json.dumps({"status": "running", "pid": child.pid}) + "\n"
                )
                try:
                    code = child.wait()
                except BaseException:
                    child.send_signal(2)
                    child.wait()
                    state.write_text(json.dumps({"status": "stopped"}) + "\n")
                    raise
            summary_path = folder / "summary.json"
            summary = (
                json.loads(summary_path.read_text()) if summary_path.exists() else {}
            )
            complete = (
                code == 0
                and summary.get("status") == "complete"
                and (folder / "checkpoint_final.pt").is_file()
            )
            state.write_text(
                json.dumps(
                    {"status": "complete" if complete else "failed", "exit_code": code}
                )
                + "\n"
            )
            if not complete:
                raise RuntimeError(
                    f"{backend} did not complete; queue halted. See {folder / 'train.log'}"
                )
            print(f"Completed {backend}", flush=True)


if __name__ == "__main__":
    main()
