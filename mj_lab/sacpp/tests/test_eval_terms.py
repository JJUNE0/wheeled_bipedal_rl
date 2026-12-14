"""utils/eval_terms.py: per-term returns add up to the masked return, end causes count each env's first episode once."""
import types

import torch

from sacpp.utils.eval_terms import EvalTermTracker


def _env(n, rew_terms, end_terms, dt=0.02):
    rm = types.SimpleNamespace(active_terms=rew_terms, _step_reward=torch.zeros(n, len(rew_terms)))
    tm = types.SimpleNamespace(active_terms=end_terms, _term_dones=torch.zeros(n, len(end_terms), dtype=torch.bool))
    base = types.SimpleNamespace(reward_manager=rm, termination_manager=tm, step_dt=dt)
    return types.SimpleNamespace(envs=types.SimpleNamespace(unwrapped=base)), rm, tm


def test_terms_sum_to_the_masked_return_and_ends_count_once():
    env, rm, tm = _env(3, ["track", "torque"], ["time_out", "base_contact"])
    tr = EvalTermTracker(env, 3, "cpu")
    ret, done_masks = torch.zeros(3), torch.zeros(3, dtype=torch.bool)
    steps = [  # (per-term rewards / dt, term flags per env)
        ([[1.0, -0.5], [2.0, -1.0], [0.5, 0.0]], [[0, 0], [0, 1], [0, 0]]),   # env 1 falls
        ([[1.0, -0.5], [9.0, -9.0], [0.5, 0.0]], [[0, 0], [0, 0], [1, 0]]),   # env 1 is ignored now; env 2 times out
        ([[1.0, -0.5], [9.0, -9.0], [9.0, 9.0]], [[1, 1], [0, 0], [0, 0]]),   # env 0 ends with both flags
    ]
    for r, f in steps:
        rm._step_reward = torch.tensor(r)
        tm._term_dones = torch.tensor(f, dtype=torch.bool)
        rewards, dones = rm._step_reward.sum(1) * 0.02, tm._term_dones.any(1)
        live = ~done_masks
        ret = torch.where(live, ret + rewards, ret)
        tr.update(live, dones)
        done_masks = done_masks | dones
    s = tr.summary()
    assert abs(s["eval_rew/track"] + s["eval_rew/torque"] - ret.mean().item()) < 1e-6
    assert abs(s["eval_rew/track"] - (3 * 1.0 + 2.0 + 2 * 0.5) * 0.02 / 3) < 1e-6
    assert s["eval_end/time_out"] == 2 / 3 and s["eval_end/base_contact"] == 2 / 3


def test_env_without_managers_gives_nothing():
    tr = EvalTermTracker(types.SimpleNamespace(num_envs=2), 2, "cpu")
    tr.update(torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
    assert tr.summary() == {} and not tr.on
