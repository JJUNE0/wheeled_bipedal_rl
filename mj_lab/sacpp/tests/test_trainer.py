"""The whole training loop (train.py -> sacpp/core/trainer.py) on the deterministic fake IsaacLab env of tests/harness/,
on the CPU: SAC++ (both presets) and TD3++ run to the end, write their logs and checkpoint, and two runs of the same
command are identical tensor for tensor. Needs tensordict and tyro; skipped without them.

To check that a refactor changes nothing, capture outputs with harness/run_script.py before the change and compare them
with harness/compare.py after it."""
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("tensordict")
pytest.importorskip("tyro")

ROOT = pathlib.Path(__file__).resolve().parents[1]
HARNESS = pathlib.Path(__file__).resolve().parent / "harness"
SMALL = ["--env_name", "Isaac-Velocity-Flat-H1-v0", "--exp_name", "t", "--seed", "1", "--no_use_wandb", "--no_cuda",
         "--no_compile", "--num_envs", "4", "--batch_size", "32", "--num_updates", "2", "--total_timesteps", "60",
         "--eval_interval", "50", "--save_interval", "0", "--buffer_size", "32", "--learning_starts", "5"]
# the current SAC++ at small widths (the preset's 1024-wide critic is slow on the CPU)
NARROW = ["--sacppmh_head_dims", "32x16x8", "--sacppmh_raw_dim", "32", "--sacppmh_actor_dims", "16x8x4"]
ALGOS = {"sacpp": ["--algo", "sacpp", *NARROW], "report": ["--algo", "sacpp", "--sacppmh_preset", "report"],
         "td3pp": ["--algo", "td3pp"]}


def _run(out, *args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    res = subprocess.run([sys.executable, str(HARNESS / "run_script.py"), "train", str(ROOT / "train.py"), str(out),
                          *args], env=env, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    return out


@pytest.mark.parametrize("algo", sorted(ALGOS))
def test_training_runs_and_is_deterministic(tmp_path, algo):
    sys.path.insert(0, str(HARNESS))
    from compare import compare

    a = _run(tmp_path / "a", *ALGOS[algo], *SMALL)
    b = _run(tmp_path / "b", *ALGOS[algo], *SMALL)
    assert (a / "metrics.csv").exists() and list((a / "models").glob("*_final.pt"))
    assert compare(str(a), str(b)) == []


# one-factor variants of the current SAC++ (small widths)
VARIANTS = {
    "k1": ["--sacppmh_num_critics", "1", "--sacppmh_uboc_scale", "0"],
    "k2": ["--sacppmh_num_critics", "2"],
    "separate_heads": ["--sacppmh_shared_layers", "0"],
    "independent_critics": ["--sacppmh_independent_critics", "1", "--sacppmh_shared_layers", "0"],
    "sale_on": ["--sacppmh_sale", "1"],
    "actor_first": ["--sacppmh_actor_first", "1"],
    "fp32_target": ["--sacppmh_target_fp32", "1"],
    "uniform_replay": ["--sacppmh_rmr", "0"],
    "no_repeated_noise": ["--sacppmh_noise_repeat_mu", "0"],
    "rep_target_tau": ["--sacppmh_sale", "1", "--td3r_target_tau", "0.1"],
    "profile": ["--sacppmh_profile_steps", "5"],
    "wide_support": ["--sacppmh_v_max", "10", "--sacppmh_g_max", "5"],
}


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_sacpp_variants_run(tmp_path, name):
    small = list(SMALL)
    if name == "profile":   # the window opens 100 vector steps after learning_starts (utils/profile.py)
        small[small.index("--total_timesteps") + 1] = "115"
    out = _run(tmp_path / name, *ALGOS["sacpp"], *VARIANTS[name], *small)
    assert (out / "metrics.csv").exists() and list((out / "models").glob("*_final.pt"))
    if name == "profile":
        assert (out / "profile.json").exists()


@pytest.mark.parametrize("algo", ["report", "td3pp"])
def test_detached_critic_in_the_actor_step_changes_nothing(tmp_path, algo):
    """--sacppmh_actor_critic_wgrad 0 only skips gradients that the next critic step discards."""
    sys.path.insert(0, str(HARNESS))
    from compare import compare

    a = _run(tmp_path / "a", *ALGOS[algo], *SMALL)
    b = _run(tmp_path / "b", *ALGOS[algo], "--sacppmh_actor_critic_wgrad", "0", *SMALL)
    assert compare(str(a), str(b)) == []
