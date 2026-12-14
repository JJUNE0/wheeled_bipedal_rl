# Third-party code

## FastTD3

- Source: https://github.com/younggyoseo/FastTD3 at commit `229ed59bbf43ea2f7a2d5d90d1076314839944d7`
- License: MIT, Copyright (c) 2025 Younggyo Seo
- Paper: Seo et al., "FastTD3: Simple, Fast, and Capable Reinforcement Learning for Humanoid Control", 2025

| file here | from FastTD3 | changes |
|---|---|---|
| `sacpp/core/trainer.py` | `fast_td3/train.py` (the training loop) | algorithm-specific code moved into `sacpp/algorithms/`; IsaacLab only (HumanoidBench, MuJoCo Playground, MTBench and rendering removed); SAC++ diagnostics, presets and checkpoints added |
| `sacpp/config/hyperparams.py` | `fast_td3/hyperparams.py` | only `BaseArgs` and the IsaacLab task classes kept; fields used only by other simulators, SimbaV2, SimNorm or rendering removed; `use_wandb` defaults to False, `env_name` to `Isaac-Velocity-Flat-G1-v0` |
| `sacpp/buffers/replay.py` | `fast_td3/fast_td3_utils.py` `SimpleReplayBuffer` | none |
| `sacpp/utils/normalization.py` | `fast_td3/fast_td3_utils.py` `EmpiricalNormalization`, `RewardNormalizer` | none |
| `sacpp/utils/checkpoint.py` | `fast_td3/fast_td3_utils.py` `save_params`, `mark_step` | none |
| `sacpp/networks/td3_actor.py` | `fast_td3/fast_td3.py` `Actor` (used by TD3++) | SimNorm head removed; layer order and initialisation unchanged |
| `sacpp/envs/isaaclab.py` | `fast_td3/environments/isaaclab_env.py` | none |

FastTD3's full license file (MIT, Copyright (c) 2025 Younggyo Seo, with the LeanRL / CleanRL notices it carries) is
kept unchanged in `licenses/FastTD3_LICENSE`; its terms apply to the files above.

## Ideas taken from other code (re-implemented, no code copied)

- FlashSAC (https://github.com/Holiday-Robot/FlashSAC, MIT): repeated exploration noise (`sacpp/utils/noise_repeat.py`).
- WarpSAC (https://github.com/wzhhasadream/warprl, MIT): the temperature start (0.01) and target entropy of the `sacpp` preset.
- co_gym (co-authors' code): directory layout and the SAC++ / TD3++ algorithm definitions of the technical report.

## External task packages (not vendored)

- G1 parkour terrains: https://github.com/shenshan222/g1-parkour-isaaclab (BSD-3-Clause, Copyright (c) 2026 Humanoid
  Parkour Course Project contributors), used at commit `12dea3d9a4fc92708223149e2874ea7015b43032`. No file is copied
  here; `sacpp/envs/extra_tasks.py` imports its `humanoid_parkour.tasks` registration when the package is installed.
