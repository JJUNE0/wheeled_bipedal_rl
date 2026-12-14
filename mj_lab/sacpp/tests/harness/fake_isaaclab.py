"""A tiny deterministic stand-in for FastTD3's IsaacLabEnv (sacpp/envs/isaaclab.py).

Same interface (num_envs, num_obs, num_actions, asymmetric_obs, max_episode_steps, reset(random_start_init),
step -> obs, rewards, dones, infos{"time_outs", "observations": {"critic", "raw": {"obs", "critic_obs"}}}), but a
linear-tanh system on the CPU with its own torch.Generator, so a training script can be run end to end without Isaac
Sim and two code versions can be compared bit for bit (run_script.py, compare.py). It never touches the global RNG.
FAKE_ISAAC_OBS / FAKE_ISAAC_ACT override the observation / action sizes (default 11 / 3), e.g. 310 / 37 to compile the
learner at Rough-G1's shapes without Isaac Sim.
"""
from __future__ import annotations

import os

import torch

N_OBS = int(os.environ.get("FAKE_ISAAC_OBS", "11"))
N_ACT = int(os.environ.get("FAKE_ISAAC_ACT", "3"))
EPISODE = 40


class IsaacLabEnv:
    def __init__(self, task_name: str, device: str, num_envs: int, seed: int, action_bounds=None):
        self.num_envs, self.device, self.action_bounds = num_envs, torch.device(device), action_bounds
        self.max_episode_steps = EPISODE
        self.num_obs, self.num_actions = N_OBS, N_ACT
        self.asymmetric_obs, self.num_privileged_obs = False, 0
        self._g = torch.Generator(device="cpu").manual_seed(10_000 + int(seed))
        self._A = 0.3 * torch.randn(N_OBS, N_OBS, generator=self._g)
        self._B = 0.5 * torch.randn(N_ACT, N_OBS, generator=self._g)
        self._s = torch.zeros(num_envs, N_OBS)
        self._t = torch.zeros(num_envs, dtype=torch.long)

    def _noise(self, *shape):
        return torch.randn(*shape, generator=self._g)

    def reset(self, random_start_init: bool = True) -> torch.Tensor:
        self._s = 0.1 * self._noise(self.num_envs, N_OBS)
        self._t = torch.zeros(self.num_envs, dtype=torch.long)
        if random_start_init:
            self._t = torch.randint(0, EPISODE, (self.num_envs,), generator=self._g)
        return self._s.to(self.device).clone()

    def step(self, actions: torch.Tensor):
        a = actions.detach().to("cpu", torch.float32)
        if self.action_bounds is not None:
            a = torch.clamp(a, -1.0, 1.0) * self.action_bounds
        s = torch.tanh(self._s @ self._A + a @ self._B) + 0.01 * self._noise(self.num_envs, N_OBS)
        reward = 1.0 - (s[:, :3] ** 2).sum(-1) - 0.01 * (a ** 2).sum(-1)
        self._t = self._t + 1
        terminated = s[:, 0].abs() > 0.9
        truncated = (self._t >= EPISODE) & ~terminated
        done = terminated | truncated
        if done.any():   # auto-reset; as in IsaacLab, the returned (and "raw") observation is the reset one
            s = s.clone()
            s[done] = 0.1 * self._noise(int(done.sum()), N_OBS)
            self._t = torch.where(done, torch.zeros_like(self._t), self._t)
        self._s = s
        obs = s.to(self.device).clone()
        infos = {"time_outs": truncated.to(self.device),
                 "observations": {"critic": None, "raw": {"obs": obs, "critic_obs": None}}}
        return obs, reward.to(self.device), done.long().to(self.device), infos

    def render(self):
        raise NotImplementedError
