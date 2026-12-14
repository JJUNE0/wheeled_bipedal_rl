"""SAC++ and TD3++ on FastTD3's massively parallel loop, laid out like co_gym.

  algorithms/  one file per algorithm (sacpp.py, td3pp.py) and what they share (base.py)
  networks/    multi-head C51 critic, tanh-Gaussian actor, SALE representation, FastTD3's TD3 actor
  buffers/     FastTD3's n-step replay, recent-mixture replay, one-step pairs
  core/        the training loop (trainer.py)
  config/      FastTD3's settings and the SAC++ presets
  envs/        FastTD3's IsaacLab wrapper
  log/         metrics.csv / summary.json writer
  utils/       distributional maths, normalisers, repeated noise, profiling, CLI helpers

Entry point: ../train.py.
"""
