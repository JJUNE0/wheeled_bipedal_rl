"""Package a lightweight, self-contained Unitree Go2 + SAC++ bundle for Google Colab.

Includes only the Go2 MJCF assets, Go2 bipedal MDP/env configs, SAC++ trainer/library,
and train/play entrypoints (skipping unrelated robot meshes, .git, logs, and GB-scale checkpoints).

Usage:
    python -m mj_lab.scripts.pack_go2_colab
    python -m mj_lab.scripts.pack_go2_colab --output /path/to/go2_bipedal_colab.zip
"""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and (p / 'lab/mj_lab').is_dir())

STANDALONE_PYPROJECT = """\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "go2-mjlab"
version = "0.1.0"
description = "Unitree Go2 rear-leg bipedal standing on mjlab + SAC++"
requires-python = ">=3.12"
dependencies = [
  "mjlab==1.6.0",
  "gymnasium",
  "cloudpickle",
  "pyyaml",
  "tensordict",
  "tyro",
  "tqdm",
  "wandb",
  "tensorboard",
  "imageio",
  "imageio-ffmpeg",
  "pillow",
]

[tool.setuptools]
packages = [
  "mj_lab",
  "mj_lab.flash_sac",
  "mj_lab.robots",
  "mj_lab.robots.go2",
  "mj_lab.scripts",
]
package-dir = {mj_lab = "."}

[tool.setuptools.package-data]
"mj_lab.robots.go2" = ["rear_stand_reference.json"]
"""

SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", "tests", "logs", ".mypy_cache",
    ".ipynb_checkpoints", "data", "build", "dist",
}
SKIP_SUFFIXES = {".pyc", ".pyo", ".pt", ".pkl", ".onnx", ".mp4", ".zip"}


def _iter_tree(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if p.suffix in SKIP_SUFFIXES:
            continue
        yield p


def build_bundle(out_zip: Path) -> Path:
    out_zip = out_zip.resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    explicit_files = [
        REPO_ROOT / "lab/mj_lab/__init__.py",
        REPO_ROOT / "lab/mj_lab/robots/__init__.py",
        REPO_ROOT / "lab/mj_lab/scripts/__init__.py",
        REPO_ROOT / "lab/mj_lab/scripts/train_go2_sacpp.py",
        REPO_ROOT / "lab/mj_lab/scripts/train_go2_walk_sacpp.py",
        REPO_ROOT / "lab/mj_lab/scripts/train_go2_walk_flashsac.py",
        REPO_ROOT / "lab/mj_lab/scripts/train_go2_walk_ppo.py",
        REPO_ROOT / "lab/mj_lab/scripts/play_sacpp.py",
        REPO_ROOT / "lab/mj_lab/scripts/pack_go2_colab.py",
    ]
    trees = [
        REPO_ROOT / "assets/unitree_go2",
        REPO_ROOT / "lab/mj_lab/robots/go2",
        REPO_ROOT / "lab/common/sacpp",
        REPO_ROOT / "lab/mj_lab/flash_sac",
    ]

    added: set[str] = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in explicit_files:
            if f.is_file():
                arc = f.relative_to(REPO_ROOT).as_posix()
                zf.write(f, arc)
                added.add(arc)
            elif f.name == "__init__.py":
                arc = f.relative_to(REPO_ROOT).as_posix()
                zf.writestr(arc, "")
                added.add(arc)

        for tree in trees:
            if not tree.is_dir():
                raise FileNotFoundError(f"Required directory missing: {tree}")
            for f in _iter_tree(tree):
                arc = f.relative_to(REPO_ROOT).as_posix()
                if arc not in added:
                    zf.write(f, arc)
                    added.add(arc)

        zf.writestr("lab/mj_lab/pyproject.toml", STANDALONE_PYPROJECT)
        added.add("lab/mj_lab/pyproject.toml")

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[PACK] Wrote {out_zip} ({len(added)} files, {size_mb:.2f} MB)")
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "go2_bipedal_colab.zip",
        help="Output zip path (default: <repo>/go2_bipedal_colab.zip)",
    )
    args = parser.parse_args()
    build_bundle(args.output)


if __name__ == "__main__":
    main()
