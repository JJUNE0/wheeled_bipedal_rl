"""Per-reward-term returns and first-episode end causes of an IsaacLab evaluation, read from the env's managers.

IsaacLab's RewardManager.compute() keeps the weighted value of every term at the current step in `_step_reward`
(value / dt), and its TerminationManager keeps the current step's term flags in `_term_dones`. Both are written before the
env resets the envs that ended, so after env.step() they describe the step just taken, also for those envs. The
evaluation sums `_step_reward * step_dt` over each env's first episode with the same mask as its return, so the terms add
up to the logged return; an env that ends counts once under every termination term that fired at its last step (a
time-out and a fall in the same step count under both). Envs without these managers (the fake env of the tests, other
simulators) give an empty summary, and nothing is computed."""
import torch


class EvalTermTracker:
    def __init__(self, env, num_envs: int, device):
        base = getattr(getattr(env, "envs", None), "unwrapped", None)
        rm, tm = getattr(base, "reward_manager", None), getattr(base, "termination_manager", None)
        self.on = hasattr(rm, "_step_reward") and hasattr(tm, "_term_dones")
        if self.on:
            self.rm, self.tm, self.dt = rm, tm, float(base.step_dt)
            self.rew_names, self.end_names = list(rm.active_terms), list(tm.active_terms)
            self.sums = torch.zeros(num_envs, len(self.rew_names), device=device)
            self.ends = torch.zeros(len(self.end_names), device=device)

    def update(self, live: torch.Tensor, done: torch.Tensor):
        """live: bool [N], the envs still in their first episode before this step; done: bool [N], the envs that ended in
        this step (an env that is not live is ignored)."""
        if self.on:
            self.sums += self.rm._step_reward * self.dt * live[:, None].float()
            self.ends += (self.tm._term_dones & (done & live)[:, None]).float().sum(0)

    def summary(self) -> dict:
        """{'eval_rew/<term>': mean over envs of the term's return, 'eval_end/<term>': share of envs whose first
        episode ended with that term}; empty without the managers."""
        if not self.on:
            return {}
        n = self.sums.shape[0]
        out = {f"eval_rew/{k}": float(v) for k, v in zip(self.rew_names, self.sums.mean(0).tolist())}
        out.update({f"eval_end/{k}": float(v) / n for k, v in zip(self.end_names, self.ends.tolist())})
        return out
