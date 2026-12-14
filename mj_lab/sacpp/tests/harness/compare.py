"""Compare two run_script.py output directories exactly.

    python sacpp/tests/harness/compare.py <dir_a> <dir_b>

train outputs: metrics.csv (wall_time_s ignored), agent_stats.jsonl (speed ignored) and every tensor of the final
checkpoint in models/ must be identical. resolve outputs: the printed settings (stdout.txt) must be identical.
Exit code 0 when they are, 1 with a list of differences otherwise.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

IGNORE = {"wall_time_s", "speed"}


def _rows_csv(path):
    with open(path) as f:
        return [{k: v for k, v in r.items() if k not in IGNORE} for r in csv.DictReader(f)]


def _rows_jsonl(path):
    with open(path) as f:
        return [{k: v for k, v in json.loads(line).items() if k not in IGNORE} for line in f if line.strip()]


def _tensors(obj, prefix=""):
    import torch

    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            yield from _tensors(obj[k], f"{prefix}/{k}")


def compare(a: str, b: str) -> list:
    diffs = []
    for name, reader in (("metrics.csv", _rows_csv), ("agent_stats.jsonl", _rows_jsonl)):
        pa, pb = os.path.join(a, name), os.path.join(b, name)
        if os.path.exists(pa) or os.path.exists(pb):
            ra, rb = reader(pa), reader(pb)
            if ra != rb:
                diffs.append(f"{name}: {len(ra)} vs {len(rb)} rows; first difference "
                             f"{next(((x, y) for x, y in zip(ra, rb) if x != y), 'in length')}")
    ca, cb = sorted(glob.glob(os.path.join(a, "models", "*.pt"))), sorted(glob.glob(os.path.join(b, "models", "*.pt")))
    if [os.path.basename(p) for p in ca] != [os.path.basename(p) for p in cb]:
        diffs.append(f"checkpoints differ: {ca} vs {cb}")
    else:
        import torch

        for pa, pb in zip(ca, cb):
            ta = dict(_tensors(torch.load(pa, map_location="cpu", weights_only=False)))
            tb = dict(_tensors(torch.load(pb, map_location="cpu", weights_only=False)))
            if ta.keys() != tb.keys():
                diffs.append(f"{os.path.basename(pa)}: tensor keys differ: {sorted(set(ta) ^ set(tb))[:6]}")
            for k in sorted(set(ta) & set(tb)):
                if ta[k].shape != tb[k].shape or not torch.equal(ta[k], tb[k]):
                    diffs.append(f"{os.path.basename(pa)}{k}: tensors differ")
    sa, sb = os.path.join(a, "stdout.txt"), os.path.join(b, "stdout.txt")
    if not os.path.exists(os.path.join(a, "metrics.csv")) and os.path.exists(sa):   # resolve mode
        la = [l for l in open(sa).read().splitlines() if l.strip()]
        lb = [l for l in open(sb).read().splitlines() if l.strip()] if os.path.exists(sb) else []
        if la != lb:
            diffs.append(f"settings differ: {next(((x, y) for x, y in zip(la, lb) if x != y), 'in length')}")
    return diffs


if __name__ == "__main__":
    d = compare(sys.argv[1], sys.argv[2])
    print("\n".join(d) if d else "identical")
    sys.exit(1 if d else 0)
