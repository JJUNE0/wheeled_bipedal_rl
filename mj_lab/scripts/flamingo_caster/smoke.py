import torch
from mjlab.envs import ManagerBasedRlEnv
from mj_lab.robots.flamingo_light.backups.stairs.caster_step_cfg import FlamingoCasterStepEnvCfg, step_phase, riser_height, advance_riser

env = ManagerBasedRlEnv(FlamingoCasterStepEnvCfg(num_envs=16), device="cuda:0")
obs, _ = env.reset()
print("OBS", {key: tuple(value.shape) for key, value in obs.items()})
band = env.reward_manager.get_term_cfg("caster_step_progress").func
assert step_phase(env)[:2, 0].tolist() == [-1.0, 1.0]
robot = env.scene["robot"]
mass = env.sim.model.body_mass[:, robot.indexing.body_ids].sum(dim=1)
assert torch.allclose(mass, torch.full_like(mass, 8.0), atol=1e-5, rtol=0)
height = riser_height(env)
assert height.min() >= .05 - 1e-5 and height.max() <= .20 + 1e-5
assert (height >= .125 - 1e-5).any() and (height <= .10 + 1e-5).any()
print("SMOKE CURRICULUM PASS", mass[0].item(), "kg; initial heights", height.tolist(), flush=True)
action = torch.zeros((16, 4), device="cuda:0")
for _ in range(30):
    obs, reward, *_ = env.step(action)
    assert torch.isfinite(reward).all() and all(torch.isfinite(value).all() for value in obs.values())
normal_load = -(env.scene["feet"].data.force[..., 2].sum(dim=1) + env.scene["casters"].data.force[..., 2].sum(dim=1))
assert normal_load.median() > 25.0, f"Invalid signed support load: {normal_load.tolist()}"
print("SMOKE PASS", "mean upward support N", normal_load.mean().item(), "caster_fz", band.caster_fz.tolist(), "initial shoulder pose", env.scene["robot"].data.joint_pos[0].tolist())
env.close()
