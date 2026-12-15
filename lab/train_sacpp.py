"""One SAC++ entry point for the common Flamingo task across three backends."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (
    ROOT / "assets/flamingo_light_v01_2_2/assets/mesh/left_shoulder_link_visual.STL"
).is_file():
    os.environ.setdefault(
        "FLAMINGO_ASSET_DIR",
        "/home/cocel/Desktop/bjy/wheeled_bipedal_rl/assets/flamingo_light_v01_2_2",
    )
for folder in (ROOT, ROOT / "lab/common", ROOT / "lab/common/sacpp"):
    sys.path.insert(0, str(folder))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--backend", choices=["mjlab", "newton", "physx"], default="mjlab"
    )
    cfg, rest = parser.parse_known_args()
    defaults = []
    for name, value in [
        ("gamma", ".99"),
        ("num_steps", "5"),
        ("batch_size", "16384"),
        ("sacppmh_target_entropy_per_dim", "-0.19049937876961914"),
    ]:
        variants = {"--" + name, "--" + name.replace("_", "-")}
        if not any(x.split("=")[0] in variants for x in rest):
            defaults.extend(["--" + name, value])
    sys.argv = [
        sys.argv[0],
        "--env_name",
        cfg.backend + ":flamingo_chn4_flat",
        *rest,
        *defaults,
    ]
    from sacpp.algorithms import ALGORITHMS
    from sacpp.core.trainer import train

    try:
        train(ALGORITHMS["sacpp"])
    except BaseException:
        if cfg.backend == "physx":
            import traceback

            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    if cfg.backend == "physx":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
