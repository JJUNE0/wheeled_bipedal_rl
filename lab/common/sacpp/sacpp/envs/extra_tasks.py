"""Isaac Lab tasks that live outside isaaclab_tasks, registered before the Isaac Sim app starts.

Isaac Lab builds an env from the gymnasium registry: `parse_env_cfg(task)` looks the task up with `gym.spec`, and
`import isaaclab_tasks` registers only the built-in tasks. A task package whose own registration uses string entry
points only can be imported before the app starts: Isaac Lab imports the "module:attr" cfg entry point inside
`parse_env_cfg`, which runs after the app is up, and gymnasium imports the env entry point at `gym.make`.

TASK_PACKAGES lists such packages. Each one is imported when it is installed (or on PYTHONPATH) and skipped otherwise.
- `humanoid_parkour.tasks`: G1 parkour terrains (https://github.com/shenshan222/g1-parkour-isaaclab, BSD-3-Clause,
  used at 12dea3d), e.g. Isaac-Velocity-Parkour-G1-Hard-v0 = Isaac Lab's G1 rough velocity task with a parkour terrain
  curriculum (stairs, boxes, gaps, slopes) and a forward-progress reward. Policy obs 310 (height scan included).
"""
from __future__ import annotations

import importlib
import importlib.util

TASK_PACKAGES = ("humanoid_parkour.tasks",)


def register() -> list[str]:
    """Import every installed TASK_PACKAGES entry (its import registers its gym ids). Returns the ones imported."""
    found = []
    for mod in TASK_PACKAGES:
        if importlib.util.find_spec(mod.split(".")[0]) is not None:
            importlib.import_module(mod)
            found.append(mod)
    return found
