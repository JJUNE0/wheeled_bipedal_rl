**English** | [한국어](README.ko.md)

# SAC++

Code for training SAC++ (soft actor-critic with a multi-head C51 critic) in IsaacLab at massive parallelism (4096 GPU envs).
The training loop is based on FastTD3, and the directory layout follows co_gym.

This repository is a cleaned-up extract of the current SAC++ from the RAL-SACPP experiment repository (`sacpp/` package, as of
2026-11-05). Older implementations (`legacy/`) and ablation variants that were not adopted (FlashSAC, XQC and transformer
critics, PER, SWD, CAPS, critic smoothing, scalar and QR critics, etc.) were removed. To reproduce older results, use the
original experiment repository.

## Current SAC++ (preset `sacpp`, the default)

It starts from the tech-report settings (preset `report`) and changes the values below. The rationale is in
`sacpp/config/sacpp.yaml`.

| Item | Value |
|---|---|
| critic | (s, a) → raw projection 1024 (AvgL1Norm) → **shared** Linear 1024 → K=5 heads × [512, 256] → 101 atoms ([-5, 5]) |
| target | mean of the K target heads (UBOC shift off, `uboc_scale 0`) + SAC entropy term; target critic in bf16 |
| actor | tanh-Gaussian MLP [512, 256, 128], temperature α₀ 0.01, target entropy +0.215·d_a (entropy of N(0, 0.3²)) |
| exploration | repeated exploration noise (hold length n ~ n⁻², n ≤ 16) |
| replay | recent-mixture replay (ρ 0.125, λ 0.45), 10M transitions total, n-step 8, γ 0.97 |
| other | SALE representation off; no critic weight gradient in the actor step |
| regime | 4096 envs, batch 16384, 4 updates per vector step (FastTD3's IsaacLab defaults except the batch, 32768 there) |

The batch was 32768 until 2026-11-11. RAL-SACPP A72 (G1 parkour Hard, seeds 1–6) found no return difference at 16384
(AUC −0.31, final −0.03) and 19.8% less time per vector step, so 16384 is now the base. The results below (A56, A60–A64)
were measured at batch 32768; pass `--batch_size 32768` to reproduce them exactly.

The temperature target and UBOC changed on 2026-11-13. Until then the target entropy was WarpSAC's −0.478·d_a (σ 0.15) and
UBOC was on. RAL-SACPP A81–A84 (G1 parkour Hard, A100-80GB) found:
- σ 0.3 raised return on seeds 1–5 and again on new seeds 6–10 (seeds 6–10: AUC +1.67, final +4.00 vs the old base). The
  optimum is a plateau over σ 0.25–0.35; return drops sharply at 0.4 and training fails at 0.5, so check σ first on a task
  with a different action scale.
- Turning UBOC off also raised return (seeds 6–10: AUC +0.46, final +1.56). Together with σ 0.3 it was no different from σ 0.3
  alone, and it removes a term, so both are in the base.
The results below up to A64 used the old values; pass `--sacppmh_target_entropy_per_dim -0.4781814516812086
--sacppmh_uboc_scale 1` (and `--batch_size 32768`) to reproduce them.

The critic costs about 4.6M MAC per sample. Without sharing the first hidden layer across heads it would be 8.8M MAC at K=5.

## Layout

```
train.py                    entry point (--algo sacpp | td3pp)
sacpp/
  algorithms/  sacpp.py     SAC++ (SACPPConfig, presets sacpp / report)
               td3pp.py     TD3++ (the report's companion method)
               base.py      shared: network build order, optimizers, target updates
  networks/    multihead.py multi-head C51 critic (with shared trunk)
               actors.py    tanh-Gaussian actor
               representation.py  SALE encoder / predictor (used by preset report)
               td3_actor.py FastTD3 actor (TD3++)
  buffers/     replay.py    FastTD3 n-step replay
               rmr.py       recent-mixture replay
               host_obs.py  host replay (observations in pinned host RAM)
               one_step.py  1-step pairs for representation learning
  core/        trainer.py   training loop (based on FastTD3 train.py)
  config/      hyperparams.py  FastTD3 command-line settings and IsaacLab task defaults
               sacpp.yaml, sacpp_report.yaml  preset values (tests check they match the Python)
  envs/        isaaclab.py  FastTD3 IsaacLab wrapper
               extra_tasks.py  registers tasks outside isaaclab_tasks (G1 parkour)
  log/         benchlog.py  metrics.csv / summary.json / agent_stats.jsonl
  utils/       distributional.py (C51, UBOC), normalization.py, noise_repeat.py, profile.py, ...
scripts/train_g1.sh         training examples for Flat-G1 / Rough-G1 / G1 parkour
scripts/sync_readme_ko.sh   regenerates the Korean READMEs from the English ones (see "README translation")
tests/                      unit tests, and a test that runs the whole loop on a fake IsaacLab env
```

## Installation

Add the packages below to an IsaacLab 2.3 / Isaac Sim 5.1 environment (torch 2.7).

```bash
pip install -e .            # torch, numpy, gymnasium, tensordict, tyro, tqdm
pip install -e '.[test]'    # pytest, pyyaml
```

## Running

```bash
# Current SAC++, Flat-G1, seed 1 (50M env steps, results under runs/)
scripts/train_g1.sh flat 1

# Rough-G1: the workaround flag for the Triton 3.3 compile bug is added automatically
scripts/train_g1.sh rough 1

# Direct call. Command-line flags take precedence over the preset (tuning one variable at a time)
python train.py --algo sacpp --env_name Isaac-Velocity-Flat-G1-v0 --seed 1 \
    --total_timesteps 12208 --eval_interval 1200 --sacppmh_num_critics 1 --sacppmh_uboc_scale 0

# The tech-report settings as they are
python train.py --algo sacpp --sacppmh_preset report --env_name Isaac-Velocity-Flat-G1-v0

# TD3++
python train.py --algo td3pp --env_name Isaac-Velocity-Flat-G1-v0
```

## G1 parkour (Isaac-Velocity-Parkour-G1-Hard-v0)

The task comes from [g1-parkour-isaaclab](https://github.com/shenshan222/g1-parkour-isaaclab) (BSD-3-Clause). It adds a
Hard parkour terrain curriculum (stairs 0.10–0.28 m, boxes 0.08–0.25 m, gaps 0.15–0.45 m, slopes) and a forward-progress
reward (weight 0.5) to IsaacLab's G1 rough velocity-tracking task. The policy observation has 310 dimensions (including a
height scan). The code is not copied into this repository; once the package is installed, `sacpp/envs/extra_tasks.py`
registers the task before IsaacLab starts.

```bash
git clone https://github.com/shenshan222/g1-parkour-isaaclab.git
cd g1-parkour-isaaclab && git checkout 12dea3d && pip install -e . && cd -

scripts/train_g1.sh parkour 1     # 50M env steps; adds --num_updates 4 and the compile workaround flag
```

Results (RAL-SACPP A56, A100-SXM4-80GB, seeds 1–3, 50M env steps, batch 32768, mean ± SE). Evaluation runs in the training env, so each
run is at a different curriculum level.

| Method | AUC | final return | wall-clock (min, median) |
|---|---:|---:|---:|
| SAC++ | 34.14 ± 0.21 | 44.77 ± 0.26 | 45.2 |
| FlashSAC (4096 envs, γ 0.97) | 31.00 ± 0.37 | 46.07 ± 0.67 | 99.7 |
| WarpSAC-A (4096 envs, γ 0.97) | 33.65 ± 0.68 | 44.48 ± 2.80 | 70.2 |
| PPO (γ 0.99, Isaac Lab default budget 3000 iterations = 294.9M steps) | — | 42.01 ± 0.58 | 164.4 |

Against FlashSAC and WarpSAC-A at γ 0.97 the final return is the same within noise; the difference is in wall-clock
(−36%, −55%). FlashSAC ran with compile off.

PPO ran the task's official rsl_rl config up to its max_iterations (RAL-SACPP A65). The budgets differ, so AUC is not
compared. At 49.15M steps PPO is at 30.86 ± 0.48 (28.6 min), and it still gains +11 after 50M. The older PPO number cut at
50M (final 29.38) covered only 1/6 of the default budget and is left out of this table. This PPO run's 49.15M return came
out 1.5 higher than the older 50M run (2.9 SE; the AUC agrees), and the cause has not been checked yet.

### Running on a 16 GB GPU (RTX 5080 etc.): shrink the replay

The replay buffer takes almost all GPU memory. It is preallocated on the GPU in fp32, and one transition is about 2.65 kB
(observation 310 × 2 (obs, next_obs) + action 37 + reward and done flags). Preset `sacpp` allocates 10M transitions in
total (`--buffer_size` = ⌈10M / num_envs⌉ = 2442), so the replay alone is 26.5 GB and does not fit even on a 24 GB GPU (on a 24 GB GPU, see host replay below).
`--buffer_size` is the length per env, and on the command line it takes precedence over the preset.

| `--buffer_size` (4096 envs) | total transitions | replay | peak process GPU memory |
|---:|---:|---:|---:|
| 2442 (preset, A56) | 10.0M | 26.5 GB | about 33 GiB (estimate; ran on A100-80GB) |
| **640 (recommended for 16 GB)** | 2.62M | 6.9 GB | **12.9 GiB (measured)** |
| 512 | 2.10M | 5.6 GB | about 11.5 GiB (estimate) |
| 384 | 1.57M | 4.2 GB | 10.1 GiB (measured) |

Memory outside the replay (Isaac Sim's 4096 envs, networks, compile) is about 5.9 GiB, and each unit of `--buffer_size`
adds about 11 MiB.

```bash
scripts/train_g1.sh parkour 1 --buffer_size 640
```

- Measured on an RTX 3090 (24 GB) as the process peak with 4096 envs, batch 32768 and compile on, over 150 vector steps (125 of them
  training = 500 updates, including the last evaluation) (2026-11-06). Not measured on a 5080 itself. 640 is recommended
  because it leaves about 3 GB of a 16 GB card for the display. Check with `nvidia-smi` the first time, and drop to 512 if
  it runs short.
- Leave the number of envs (`--num_envs`) as it is. Changing it changes the data distribution relative to the batch and the
  number of vector steps at the same time.
- A smaller replay can change results. It is not the same setting as the results table above (10M replay), so state the
  replay size when comparing.

### Running on a 24 GB GPU (RTX 3090 etc.): host replay

Instead of shrinking the replay, `--sacppmh_replay_obs_host 1` keeps the replay's observation arrays (about 94% of its
bytes) in page-locked host RAM that the GPU reads directly over PCIe (`sacpp/buffers/host_obs.py`). Actions, rewards and
flags stay on the GPU. The draws and values are the same as the all-GPU replay (checked bit for bit in
`tests/test_host_obs.py`); only the memory placement and the speed change. The full 10M replay then fits a 24 GB card,
and so do more envs at the same 10M transitions:

```bash
scripts/train_g1.sh parkour 1 --sacppmh_replay_obs_host 1                                   # 4096 envs, 10M replay
scripts/train_g1.sh parkour 1 --sacppmh_replay_obs_host 1 --num_envs 16384 --buffer_size 611  # 16384 envs, 10M replay
```

G1 parkour on one RTX 3090 (RAL-SACPP A90, seeds 1-5, base σ 0.3 without UBOC, batch 16384; return at 60 min of
training clock, evaluations excluded; mean ± SE):

| replay | GPU | ms / vector step | card GiB | host RSS GiB | return at 60 min |
|---|---|---:|---:|---:|---:|
| GPU, 10M (preset) | A100-80GB | 110 | 30.5 | 7.7 | 49.79 ± 0.09 |
| GPU, 5M (`--buffer_size 1221`, the most a 3090 holds) | RTX 3090 | 147 | 18.0 | 7.6 | 47.49 ± 0.21 |
| host, 10M, 4096 envs | RTX 3090 | 169 | 7.3 | 39.6 | 49.24 ± 0.04 |
| host, 10M, 16384 envs | RTX 3090 | 277 | 13.0 | 46.9 | 50.59 ± 0.10 |
| PPO (Isaac Lab default) | RTX 3090 | - | - | - | 34.55 ± 0.50 |

- The machine needs about 40 GiB (4096 envs) or 47 GiB (16384 envs) of free host RAM; the pinned arrays cannot be swapped.
- Early on the RTX 3090 is behind the A100 (AUC over 60 min 39.5 vs 42.4), because each vector step is slower. By 60 min
  host replay with 16384 envs is at or above the A100 run. The A100 comparison is across machines.
- Without host replay the 3090 holds only a 5M replay, which ends lower.

## Analysis results

These results come from the RAL-SACPP experiment repository, where the raw data and judging scripts live.

- **A50, critic bias** (Flat-G1, Rough-G1, Rough-H1, measured with `--sacppmh_qbias_evals`):
  - The critic does not overestimate at any head count K. It underestimates early in training and is within ±1.2% at 49M
    steps. More heads are slightly more pessimistic.
  - On Rough-G1 the late-phase return of K5 is +1.45 (about 5 SE) above K1. On Rough-H1 K1 and K5 do not differ.
  - The late return collapse of Flat-G1 K5 seed 2 came from the critic extrapolating wrongly on new actions.

- **A60, head count K** (G1 parkour Hard, A100-80GB, seeds 1–3, mean ± SE, other settings preset `sacpp`):

  | K | AUC | final | time per vector step (vs K5) |
  |---:|---:|---:|---:|
  | 1 (UBOC also off) | 33.23 ± 0.30 | 43.38 ± 0.60 | −19.8% |
  | 2 | 33.60 ± 0.20 | 43.39 ± 0.08 | −16.5% |
  | 3 | 34.50 ± 0.35 | 44.34 ± 0.30 | −11.4% |
  | 5 (default) | 34.14 ± 0.21 | 44.77 ± 0.26 | — |
  | 10 | 34.37 ± 0.30 | 44.81 ± 0.62 | +33.1% |

  - K3 matches K5 in return within noise (AUC +0.36, final −0.43) and is 11.4% faster. By the pre-registered rule it can
    replace K5.
  - K1 and K2 have lower return. K1 also turns UBOC off, but A62 found no difference with UBOC off, so K1's loss is read as
    coming from the head count. K10 makes no difference and only costs 33% more time.
  - This is seeds 1–3 only, so the default stays K5. Changing it needs confirmation on new seeds.

- **A62, UBOC off** (`--sacppmh_uboc_scale 0`, G1 parkour Hard, A100-80GB, seeds 1–3, off − on):
  - K3: AUC −0.35, final +1.09. K5: AUC +0.11, final +0.58. Both are within noise, so there is no difference.
  - A84 (seeds 6–10, 5 seeds) later found a gain from turning it off (AUC +0.46, final +1.56), and UBOC is off in the
    base since 2026-11-13 (see the top section).

- **A61, SALE on** (`--sacppmh_sale 1`, G1 parkour Hard, A100-80GB, seeds 1–3):
  - Turning SALE on does not raise return. At K3 there is no difference.
  - At K5 the AUC is 0.72 lower, which the rule reads as "SALE costs return". The final difference is within noise.
  - Time per vector step is +5–6%. This result supports the current default (SALE off).

- **A63, multi-head vs K independent critics** (`--sacppmh_independent_critics 1 --sacppmh_shared_layers 0`, G1 parkour
  Hard, A100-80GB, seeds 1–3). Independent critics keep even the raw projection separate per critic.

  | K | critic | parameters | AUC | final | ms / vector step (same GPU) |
  |---:|---|---:|---:|---:|---:|
  | 3 | multi-head | 3.45M | 34.50 ± 0.35 | 44.34 ± 0.30 | 118.4 |
  | 3 | independent | 6.26M | 32.80 ± 0.44 | 42.64 ± 0.52 | 163.5 |
  | 5 | multi-head (default) | 4.82M | 34.14 ± 0.21 | 44.77 ± 0.26 | 133.6 |
  | 5 | independent | 10.44M | 33.55 ± 1.05 | 43.20 ± 0.52 | 219.4 |

  - At K3 multi-head is 1.70 higher in both AUC and final. At K5 the final is 1.57 higher and the AUC difference is within
    noise.
  - Multi-head takes 28% (K3) and 39% (K5) less time per vector step, with 0.55× and 0.46× the parameters.
  - On this task there is no trade-off between return and time. Using it as a paper claim needs confirmation on seeds 4–6.

- **A64, disagreement between critics** (G1 parkour Hard, seeds 1–3, descriptive). The spread S of the heads' Q estimates
  was logged throughout training.
  - The multi-head S halves in the first 4M env steps and rises again to 0.019 at 8–10M. After that it stays at
    0.013–0.016 (about 0.15 atoms) to the end, so it does not vanish by the end of training.
  - As a ratio to |Q̄| it falls from about 3% to 1%, because Q̄ grows. As a ratio to the within-head distribution width
    (`dist_std`) it grows from 2% to 12%.
  - The S of independent critics (A63) is 1.35–2.3× that of multi-head. K, UBOC and SALE barely change S.
  - This repository also writes the same statistics to `agent_stats.jsonl` at every evaluation. A64 used RAL-SACPP's
    logging-only flag for a denser logging interval.

If `BENCH_OUT` is set, `metrics.csv` (evaluation return and `wall_time_s`), `summary.json`, `agent_stats.jsonl`,
`policy_final.pt` and `checkpoint_final.pt` are written under it.

Main flags (`--sacppmh_<name>`; the full list with descriptions is `SACPPConfig` in `sacpp/algorithms/sacpp.py`):

| Flag | Meaning |
|---|---|
| `num_critics`, `uboc_scale` | head count K, UBOC shift scale (use K=1 with `uboc_scale 0`) |
| `shared_layers` | number of hidden layers shared by the heads (0 = fully separate, as in the report) |
| `independent_critics` | 1 gives K independent critics that keep even the raw projection separate (ablation, with `shared_layers 0`) |
| `head_dims`, `raw_dim`, `actor_dims` | widths. Write `x` instead of commas: `1024x512x256` |
| `sale` | 1 turns the SALE representation on (report setting) |
| `rmr` | 0 gives uniform replay |
| `replay_obs_host` | 1 keeps the replay's observations in pinned host RAM (fits the 10M replay on a 24 GB GPU) |
| `noise_repeat_mu`, `noise_repeat_max` | repeated exploration noise (0 turns it off) |
| `target_fp32`, `actor_first`, `actor_critic_wgrad` | precision and update order |
| `obsnorm_persistent_reductions` | 0 on Rough (compile bug workaround) |
| `profile_steps` | if above 0, writes per-phase loop times to `profile.json` |

## Tests

```bash
pytest
```

The whole training loop runs on the fake IsaacLab env in `tests/harness/` (CPU, deterministic). To check that a refactor did
not change results, produce before/after outputs with `tests/harness/run_script.py` and compare them bit for bit with
`tests/harness/compare.py`. When this repository was created, it was compared with the original experiment repository's
code this way. The current SAC++, the `report` preset, TD3++, K=1, and the SALE, actor-first and uniform-replay variants all
matched in metrics, statistics and checkpoint tensors.

## README translation

`README.md` is the source. `README.ko.md` is generated from it by `scripts/sync_readme_ko.sh`, which translates with the
smallest Claude model (Haiku) through the `claude` CLI. The Korean file records the SHA-256 of the English file it was made
from, so a stale translation is detected. Edit only the English file; the commit hook regenerates the Korean one.

```bash
scripts/sync_readme_ko.sh          # regenerate stale translations
scripts/sync_readme_ko.sh --check  # exit 1 if any translation is stale
```

## Attribution

Files taken from FastTD3 (MIT) and what was changed are listed in `THIRD_PARTY.md`.
