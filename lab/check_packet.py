"""Compare batched GPU-training PacketPd with the installed deployment reference on CPU."""

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "lab"), str(ROOT), str(ROOT / "lab/common")]
from mj_lab.deployment_paths import sdk_root
from flamingo_common.control import PacketPD


def main(runtime):
    sys.path.insert(0, str(runtime))
    from sdk.flamingo_light.f4_light_sdk.extensions import load_config
    from sdk.flamingo_light.f4_light_sdk.extensions.action import motor_targets
    from sim2sim.flamingo_light.physics import FlamingoActionAdapter, load_physics

    cfg = load_config(runtime / "sim2real/flamingo_light/configs/flat_s2_20k.yaml")
    physical = load_physics("identified", cfg)
    rng = np.random.default_rng(42)
    n = 4
    batch = PacketPD(n, "cpu")
    references = [FlamingoActionAdapter(physical) for _ in range(n)]
    max_error = 0.0
    for tick in range(32):
        q = rng.uniform(-0.7, -0.1, (n, 4)).astype("float32")
        v = rng.uniform(-8, 8, (n, 4)).astype("float32")
        if tick == 0:
            batch.reset(torch.arange(n), torch.tensor(q), torch.tensor(v))
            batch.delay[:] = torch.arange(4)
            pending = [
                deque([np.r_[q[i, :2], v[i, 2:]].copy() for _ in range(i)])
                for i in range(n)
            ]
        if tick % 4 == 0:
            action = rng.uniform(-1, 1, (n, 4)).astype("float32")
            batch.set_action(torch.tensor(action), torch.tensor(q), torch.tensor(v))
            target = [
                motor_targets(
                    action[i].tolist(),
                    {"dof_pos": q[i, :2].tolist(), "dof_vel": v[i].tolist()},
                    cfg["robot"],
                )
                for i in range(n)
            ]
        actual = batch.torque(torch.tensor(q), torch.tensor(v)).numpy()
        expected = []
        for i, reference in enumerate(references):
            pending[i].append(np.array(target[i], np.float32))
            expected.append(
                reference.compute_packet(pending[i].popleft(), q[i], v[i], i)
            )
        max_error = max(max_error, float(np.abs(actual - np.array(expected)).max()))
    if max_error > 1e-4:
        raise RuntimeError(f"PacketPd parity failed: {max_error}")
    result = {
        "max_torque_error": max_error,
        "delays": [0, 1, 2, 3],
        "steps": 32,
        "pass": True,
    }
    folder = ROOT / "lab/logs/checks"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "packet_parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=sdk_root(),
    )
    main(parser.parse_args().runtime_root)
