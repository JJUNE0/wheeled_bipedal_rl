"""The algorithms (co_gym algorithms/): one module per algorithm, each a class the shared loop (core/trainer.py) runs.

  sacpp.py  SAC++  — the main method (presets 'sacpp' = current, 'report' = the technical report)
  td3pp.py  TD3++  — the report's companion method
  base.py   what they share: network construction order, optimisers, representation update, target updates
"""
from sacpp.algorithms.sacpp import SACPP
from sacpp.algorithms.td3pp import TD3PP

ALGORITHMS = {"sacpp": SACPP, "td3pp": TD3PP}

__all__ = ["ALGORITHMS", "SACPP", "TD3PP"]
