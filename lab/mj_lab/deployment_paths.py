"""Locate a separate SDK checkout for optional policy export/transfer tools."""

import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def sdk_root():
    configured = os.environ.get("WHEELED_BIPEDAL_SDK_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    # Worktrees keep training and deployment code checked out simultaneously.
    result = subprocess.run(
        ["git", "-C", str(ROOT), "worktree", "list", "--porcelain"],
        capture_output=True, text=True, check=False,
    )
    for record in result.stdout.split("\n\n"):
        lines = record.splitlines()
        if "branch refs/heads/sdk" in lines:
            return Path(next(line[9:] for line in lines if line.startswith("worktree ")))
    return ROOT.parent / "wheeled_bipedal_sdk"


def require_sdk():
    root = sdk_root()
    if not (root / "sim2sim").is_dir():
        raise FileNotFoundError(
            f"SDK checkout missing at {root}. Check out branch sdk separately and set "
            "WHEELED_BIPEDAL_SDK_ROOT=/path/to/sdk-checkout."
        )
    return root
