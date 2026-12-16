"""Locate a separate SDK checkout for optional policy export/transfer tools."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sdk_root():
    configured = os.environ.get("WHEELED_BIPEDAL_SDK_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return ROOT.parent / "robot_sdk"


def require_sdk():
    root = sdk_root()
    if not (root / "sim2sim").is_dir():
        raise FileNotFoundError(
            f"SDK checkout missing at {root}. Clone JJUNE0/robot_sdk separately and set "
            "WHEELED_BIPEDAL_SDK_ROOT=/path/to/sdk-checkout."
        )
    return root
