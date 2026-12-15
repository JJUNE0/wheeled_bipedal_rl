"""Check Newton USD import; does not run Kamino or establish dynamic parity."""
from pathlib import Path as _Path
import sys as _sys
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "assets").is_dir() and (p / "lab").is_dir())
_sys.path.insert(0, str(_repo / "lab/common/benchmark_3sim"))
import argparse
import json
from pathlib import Path

import newton

from prepare_usd import REPO

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--usd", type=Path, default=REPO / "artifacts/benchmark_3sim/flamingo_light_chn4.usda")
args = parser.parse_args()
builder = newton.ModelBuilder()
result = builder.add_usd(str(args.usd), floating=True, enable_self_collisions=False, load_visual_shapes=False)
audit_path = args.usd.parent / "asset_audit.json"
audit = json.loads(audit_path.read_text())
assert builder.body_count == len(audit["bodies"]), builder.body_count
assert builder.shape_count == len(audit["collision_meshes"]), builder.shape_count
assert builder.shape_count > 0
assert abs(sum(builder.body_mass) - audit["prepared_total_mass"]) < 1e-6
for loop in audit["loop_joints"]:
    assert any(label.endswith("/" + loop["name"]) for label in builder.joint_label), loop
summary = {"bodies": builder.body_count, "joints": builder.joint_count, "shapes": builder.shape_count,
           "mass": sum(builder.body_mass), "status": "PASS (import only; solver stepping not tested)"}
audit["newton_import"] = summary
audit_path.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(summary, indent=2))
