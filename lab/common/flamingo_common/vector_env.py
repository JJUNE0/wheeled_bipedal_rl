"""Common flat task for IsaacLab3/Newton and IsaacLab/PhysX SAC++ training.

Autoreset is performed only after cloning true terminal Actor/Critic states.
Actor history is term-major, oldest-to-newest, matching mjlab and deployment.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from . import kernels as k
from .control import Command, PacketPD
from .critic import CRITIC_DIM, CRITIC_TERMS
from .critic import observation as critic_observation
from .drivers import ROOT, Physics
from .spec import ACTOR_TERMS, REWARDS


class Scene(dict):
    pass


class StateData:
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        e = self.env
        p = e.physics
        if name == "default_joint_pos":
            return p.default_q
        if name == "default_joint_vel":
            return p.default_v
        if name == "heading_w":
            q = p.data("root_link_quat_w")
            w, x, y, z = q.unbind(1)
            return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        result = p.data(name)
        if name == "root_link_pos_w":
            result = result.clone()
            result[:, 2] -= p.pose["base_z"] - 0.001 - 0.269
        return result


class ContactData:
    def __init__(self, env, ids):
        self.env = env
        self.ids = ids

    @property
    def force(self):
        return self.env.physics.forces()[:, self.ids]

    @property
    def force_history(self):
        return self.env.physics.force_history()[:, self.ids]

    @property
    def current_air_time(self):
        return self.env.physics.air_time()[:, self.ids]


class FlamingoVectorEnv:
    asymmetric_obs = True
    num_obs = 69
    num_privileged_obs = CRITIC_DIM
    num_actions = 4

    def __init__(self, args, device="cuda:0"):
        self.args = args
        self.num_envs = args.num_envs
        self.device = torch.device(device)
        self.domain_randomization = args.domain_randomization
        self._eval_mode = False
        self.step_dt = 0.02
        self.max_episode_steps = round(args.episode_seconds / self.step_dt)
        self.max_episode_length = self.max_episode_steps
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=device
        )
        self.physics = Physics(args, device)
        n, j = self.num_envs, len(self.physics.joint_names)
        self.act_ids = self.physics.act_ids
        self.data = StateData(self)
        self.scene = Scene(
            robot=SimpleNamespace(
                data=self.data,
                joint_names=self.physics.joint_names,
                body_names=self.physics.body_names,
                indexing=SimpleNamespace(joint_v_adr=torch.arange(j, device=device)),
            )
        )
        self.scene.env_origins = self.physics.origins
        groups = {
            "feet": ["left_wheel_link", "right_wheel_link"],
            "legs": ["left_leg_link", "right_leg_link"],
            "base": ["base_link"],
            "casters": [
                "FL_caster_link",
                "FR_cater_link",
                "RL_caster_link",
                "RR_caster_link",
            ],
        }
        for name, names in groups.items():
            ids = [self.physics.contact_body_names.index(x) for x in names]
            self.scene[name] = SimpleNamespace(data=ContactData(self, ids))
        self.wheel_body_ids = [self.physics.body_names.index(n) for n in groups["feet"]]
        self.scene["terrain_scan"] = SimpleNamespace(
            cfg=SimpleNamespace(max_distance=3.0)
        )
        self.scene["wheel_height_scan"] = SimpleNamespace()
        self.command = Command(self)
        self.command_manager = SimpleNamespace(
            get_term=lambda _: self.command, get_command=lambda _: self.command.command
        )
        self.action_manager = SimpleNamespace(
            action=torch.zeros(n, 4, device=device),
            prev_action=torch.zeros(n, 4, device=device),
        )
        self.torque = torch.zeros(n, j, device=device)
        self.motor_torque = torch.zeros_like(self.torque)
        self.sim = SimpleNamespace(
            data=SimpleNamespace(qfrc_actuator=self.motor_torque)
        )
        self.termination_manager = SimpleNamespace(
            terminated=torch.zeros(n, dtype=torch.bool, device=device),
            active_terms=["bad_orientation", "shoulder_pos_limit", "time_out"],
            _term_dones=torch.zeros(n, 3, dtype=torch.bool, device=device),
        )
        self.reward_manager = SimpleNamespace(
            active_terms=list(REWARDS), _step_reward=torch.zeros(n, 27, device=device)
        )
        self.envs = SimpleNamespace(unwrapped=self)
        self.packet = PacketPD(n, device)
        self.history = [
            torch.zeros(n, 3, width, device=device) for _, width, _, _ in ACTOR_TERMS
        ]
        self.episode_return = torch.zeros(n, device=device)
        self.logs = {}
        fit_path = ROOT / "artifacts/benchmark_3sim/usd_passive_fit.json"
        self.passive_fit = (
            json.loads(fit_path.read_text()) if fit_path.exists() else None
        )
        if self.domain_randomization and self.passive_fit is None:
            raise FileNotFoundError(
                "Run lab/common/benchmark_3sim/fit_usd_passives.py before randomized USD resets"
            )
        self.push_timer = torch.empty(n, device=device).uniform_(10.0, 15.0)
        self.reset(random_start_init=False)
        print(
            f"Flamingo {self.physics.kind}: {n} envs, Actor=69, Critic={CRITIC_DIM}, rewards={len(REWARDS)}, DR={self.domain_randomization}",
            flush=True,
        )

    def _reset_ids(self, ids):
        q = self.physics.default_q[ids].clone()
        yaw = torch.zeros(len(ids), device=self.device)
        xy = torch.zeros(len(ids), 2, device=self.device)
        vel = torch.zeros(len(ids), 6, device=self.device)
        if self.domain_randomization:
            q[:, self.act_ids[:2]] += torch.empty(
                len(ids), 2, device=self.device
            ).uniform_(-0.06, 0.08)
            yaw.uniform_(-math.pi, math.pi)
            xy.uniform_(-0.5, 0.5)
            vel.uniform_(-0.2, 0.2)
            if self.passive_fit:
                for i, side in enumerate(("left", "right")):
                    sh = q[:, self.act_ids[i]]
                    for coeff, name in zip(self.passive_fit[side], ("leg", "upper")):
                        value = torch.zeros_like(sh)
                        for c in reversed(coeff):
                            value = value * sh + c
                        q[
                            :,
                            self.physics.joint_names.index(
                                side + "_" + name + "_joint"
                            ),
                        ] = value
        self.physics.reset(ids, q, vel, yaw, xy)
        self.episode_length_buf[ids] = 0
        self.episode_return[ids] = 0.0
        self.action_manager.action[ids] = 0.0
        self.action_manager.prev_action[ids] = 0.0
        self.torque[ids] = 0.0
        self.command.reset(ids)
        self.packet.reset(
            ids,
            self.data.joint_pos[:, self.act_ids],
            self.data.joint_vel[:, self.act_ids],
            self.domain_randomization,
        )
        self.push_timer[ids] = torch.empty(len(ids), device=self.device).uniform_(
            10.0, 15.0
        )

    def _observations(self, reset_ids=None):
        pieces = []
        for i, (name, width, scale, noise) in enumerate(ACTOR_TERMS):
            current = k.observation(self, name, critic=False).clone()
            if noise and not self._eval_mode:
                current += torch.empty_like(current).uniform_(-noise, noise)
            current = current.clamp(-100, 100) * torch.as_tensor(
                scale, device=self.device
            )
            h = self.history[i]
            if reset_ids is None:
                h[:, :-1] = h[:, 1:].clone()
                h[:, -1] = current
            else:
                h[reset_ids] = current[reset_ids, None, :]
            pieces.append(h.reshape(self.num_envs, -1))
        # Exact downward ray intersections with the only terrain in this flat
        # task: z=0. Yaw-aligned 2x16 rays share the physical base's height.
        # These are measured clearances, not zero padding or reward-height shifts.
        position = self.physics.data("root_link_pos_w")
        z = position[:, 2:3]
        distance = torch.where((z >= 0) & (z <= 3.0), z, -torch.ones_like(z))
        self.scene["terrain_scan"].data = SimpleNamespace(
            frame_pos_w=position[:, None, :],
            hit_pos_w=torch.zeros(self.num_envs, 32, 3, device=self.device),
            distances=distance.expand(-1, 32),
        )
        wheel_z = self.physics.data("body_link_pos_w")[:, self.wheel_body_ids, 2]
        self.scene["wheel_height_scan"].data = SimpleNamespace(
            heights=wheel_z.clamp(0, 1.5)
        )
        actor = torch.cat(pieces, 1).clone()
        privileged = critic_observation(self).clone()
        if not torch.isfinite(actor).all() or not torch.isfinite(privileged).all():
            raise RuntimeError("Nonfinite training observations")
        return actor, privileged

    def reset_with_critic_obs(self, random_start_init=True, **kwargs):
        ids = torch.arange(self.num_envs, device=self.device)
        self._reset_ids(ids)
        if random_start_init:
            self.episode_length_buf.random_(0, self.max_episode_steps)
        return self._observations(reset_ids=ids)

    def reset(self, random_start_init=True, **kwargs):
        return self.reset_with_critic_obs(random_start_init, **kwargs)[0]

    @torch.no_grad()
    def step(self, actions):
        self.action_manager.prev_action.copy_(self.action_manager.action)
        self.action_manager.action.copy_(actions.detach().clamp(-1, 1))
        self.packet.set_action(
            self.action_manager.action,
            self.data.joint_pos[:, self.act_ids],
            self.data.joint_vel[:, self.act_ids],
        )
        trip = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for _ in range(4):
            q = self.data.joint_pos[:, self.act_ids]
            v = self.data.joint_vel[:, self.act_ids]
            self.motor_torque.zero_()
            self.motor_torque[:, self.act_ids] = self.packet.torque(q, v)
            self.torque.copy_(self.motor_torque)
            if not self.physics.native:
                self.torque[:, self.act_ids] -= (
                    self.physics.friction * torch.tanh(v / 0.1) + self.physics.drag * v
                )
                caster = [
                    i
                    for i, n in enumerate(self.physics.joint_names)
                    if n.endswith("_caster_joint")
                ]
                self.torque[:, caster] = -0.001 * self.data.joint_vel[:, caster]
            self.physics.step(self.torque)
            sh = self.data.joint_pos[:, self.act_ids[:2]]
            trip |= ((sh < -0.77) | (sh > 0.07)).any(1)
        self.episode_length_buf += 1
        tilt = self.data.projected_gravity_b[:, 2] > -math.cos(0.60)
        truncated = self.episode_length_buf >= self.max_episode_steps
        terminated = tilt | trip
        self.termination_manager.terminated = terminated
        self.termination_manager._term_dones = torch.stack((tilt, trip, truncated), 1)
        terms = []
        for term in REWARDS.values():
            terms.append(term["func"](self, **term["params"]) * term["weight"])
        self.reward_manager._step_reward = torch.stack(terms, 1)
        reward = self.reward_manager._step_reward.sum(1) * self.step_dt
        if not torch.isfinite(reward).all():
            raise RuntimeError("Nonfinite training reward")
        self.episode_return += reward
        self.command.advance()
        if self.domain_randomization:
            self.push_timer -= self.step_dt
            push_ids = (self.push_timer <= 0).nonzero().flatten()
            if len(push_ids):
                self.physics.push(push_ids)
                self.push_timer[push_ids] = torch.empty(
                    len(push_ids), device=self.device
                ).uniform_(10.0, 15.0)
        terminal_actor, terminal_critic = self._observations()
        done = terminated | truncated
        ids = done.nonzero().flatten()
        actor, critic = terminal_actor.clone(), terminal_critic.clone()
        if len(ids):
            self.logs = {
                "Episode/return_mean": float(self.episode_return[ids].mean()),
                "Episode/length_mean": float(
                    self.episode_length_buf[ids].float().mean()
                ),
            }
            self._reset_ids(ids)
            reset_actor, reset_critic = self._observations(reset_ids=ids)
            actor[ids] = reset_actor[ids]
            critic[ids] = reset_critic[ids]
        return (
            actor,
            reward,
            done.long(),
            {
                "time_outs": truncated.clone(),
                "observations": {
                    "critic": critic,
                    "raw": {"obs": terminal_actor, "critic_obs": terminal_critic},
                },
            },
        )

    def set_eval_mode(self, on):
        self._eval_mode = on

    def extra_logs(self):
        return self.logs

    def save_env_files(self, directory):
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        (p / "environment.json").write_text(
            json.dumps(
                {
                    "backend": self.physics.kind,
                    "actor": 69,
                    "critic": CRITIC_DIM,
                    "critic_terms": [
                        {"name": n, "width": w, "scale": s, "clip": c}
                        for n, w, s, c, _ in CRITIC_TERMS
                    ],
                    "reward_weights": {n: t["weight"] for n, t in REWARDS.items()},
                    "dr": self.domain_randomization,
                    "physics_stats": self.physics.physics_stats,
                    "asset": str(self.physics.pose),
                },
                indent=2,
            )
            + "\n"
        )

    def close(self):
        self.physics.close()
