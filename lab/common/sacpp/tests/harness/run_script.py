"""Run train.py against the fake IsaacLab env, on the CPU, deterministically.

    python sacpp/tests/harness/run_script.py train   <script.py> <out_dir> [script args ...]
    python sacpp/tests/harness/run_script.py resolve <script.py> <out_dir> [script args ...]

train: the whole script runs (use small sizes and --no_compile --no_cuda); benchlog writes metrics.csv /
agent_stats.jsonl into <out_dir>, the final checkpoint lands in <out_dir>/models/. resolve: the script stops when it
creates its environment, i.e. right after it has resolved and printed its settings (stdout -> <out_dir>/stdout.txt).
Needs torch, tensordict and tyro; wandb and Isaac Sim are faked.
"""
from __future__ import annotations

import contextlib
import io
import os
import runpy
import sys
import types

os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))


class Resolved(Exception):
    """Raised by the fake environment in 'resolve' mode: the settings have been printed."""


def _install_fakes(mode: str):
    sys.path.insert(0, HERE)
    import fake_isaaclab

    env_cls = fake_isaaclab.IsaacLabEnv
    if mode == "resolve":
        def env_cls(*a, **k):
            raise Resolved()
    module = types.ModuleType("sacpp.envs.isaaclab")
    module.IsaacLabEnv = env_cls
    sys.modules["sacpp.envs.isaaclab"] = module
    wandb = types.ModuleType("wandb")
    wandb.init = wandb.log = lambda *a, **k: None
    wandb.Video = lambda *a, **k: None
    sys.modules["wandb"] = wandb


def main(argv):
    mode, script, out_dir, *args = argv
    if mode not in ("train", "resolve"):
        raise SystemExit("mode must be train or resolve")
    script, out_dir = os.path.abspath(script), os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    import torch

    torch.set_num_threads(1)
    _install_fakes(mode)
    os.environ["BENCH_OUT"] = out_dir
    os.chdir(out_dir)
    sys.argv = [script, *args]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(script, run_name="__main__")
    except Resolved:
        pass
    finally:
        with open(os.path.join(out_dir, "stdout.txt"), "w") as f:
            f.write(buf.getvalue())


if __name__ == "__main__":
    main(sys.argv[1:])
