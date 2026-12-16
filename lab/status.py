"""Read the three training jobs without importing a simulator or allocating GPU memory."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab/common"))


from flamingo_common.experiment import checkpoint_directory, load_profile, run_directory


def status():
    args = load_profile()["args"]
    num_envs, total_steps = args["num_envs"], args["total_timesteps"]
    rows = []
    for backend in ("mjlab", "newton", "physx"):
        folder = run_directory(backend, args["seed"])
        pid = int((folder / "pid").read_text()) if (folder / "pid").exists() else None
        active = (
            pid is not None
            and Path(f"/proc/{pid}/cmdline").exists()
            and b"lab/train_sacpp.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
        )
        path = folder / "train.log"
        text = path.read_text(errors="replace") if path.exists() else ""
        steps = re.findall(rf"(\d+)/{total_steps}", text)
        vector_step = int(steps[-1]) if steps else 0
        metrics = []
        if (folder / "metrics.csv").exists():
            with (folder / "metrics.csv").open() as f:
                metrics = list(csv.DictReader(f))
        summary = (
            json.loads((folder / "summary.json").read_text())
            if (folder / "summary.json").exists()
            else {}
        )
        if summary.get("status") == "complete":
            # Kit may exit before tqdm flushes its last increment. The completed
            # summary records the actual number of collected transitions.
            vector_step = max(vector_step, int(summary.get("env_steps", 0)) // num_envs)
        run_status = (
            json.loads((folder / "run_status.json").read_text())
            if (folder / "run_status.json").exists()
            else {}
        )
        checkpoints = checkpoint_directory(backend, args["seed"])
        files = list(checkpoints.glob("*.pt")) if checkpoints.exists() else []
        latest = max(files, key=lambda p: p.stat().st_mtime) if files else None
        rows.append(
            {
                "backend": backend,
                "state": "running"
                if active
                else run_status.get("status", summary.get("status", "not_running")),
                "pid": pid,
                "vector_steps": vector_step,
                "frames": vector_step * num_envs,
                "target_frames": total_steps * num_envs,
                "latest_checkpoint": str(latest) if latest else None,
                "latest_metric": metrics[-1] if metrics else None,
                "log": str(path),
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = status()
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for row in rows:
            if row["state"] == "existing_policy":
                print("mjlab    existing_policy  flat_s2_20000.onnx (no retraining)")
                continue
            print(
                f"{row['backend']:8} {row['state']:12} step={row['vector_steps']:6,} frames={row['frames']:11,}/{row['target_frames']:,} pid={row['pid']}"
            )
