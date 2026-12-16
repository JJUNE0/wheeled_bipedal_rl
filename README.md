# Wheeled Bipedal RL — training

`main` manages training code and robot assets. Deployment code is maintained
separately on branch [`sdk`](https://github.com/JJUNE0/wheeled_bipedal_rl/tree/sdk).

```text
lab/
  mj_lab/          mjlab tasks (Flamingo Light, TITA, Go2)
  newton/          IsaacLab 3 Newton/Kamino
  isaaclab/        IsaacLab PhysX
  common/          SAC++ learner, common task/controller, evaluation tools
assets/            robot XML, meshes and supporting asset files
docs/              simulator audits and experiment results
```

See [training instructions](lab/README.md) and
[identified policy selection](docs/benchmark_3sim/identified_checkpoint_selection.md).

The source directory is `lab/mj_lab/`; there is no root `mj_lab` link.
The installed Python package remains `mj_lab` for saved checkpoint compatibility.
Install it with `pip install -e lab/mj_lab`, or use `PYTHONPATH="$PWD/lab"`
for module commands from a source checkout. `lab` is not a Python package.

The selected flat policy is `flat_s2_20000.onnx`; its deployment configuration
and ONNX are versioned on `sdk`.

## Training environment

```bash
uv venv --python /usr/bin/python3.12 ~/venvs/mjlab
uv pip install --python ~/venvs/mjlab/bin/python \
  'mjlab==1.6.0' -e lab/mj_lab 'torch==2.9.1' --torch-backend=cu128
uv pip install --python ~/venvs/mjlab/bin/python -e lab/common/sacpp
source ~/venvs/mjlab/bin/activate
python3 lab/status.py
python3 lab/run_sequential.py --dry-run
```

The three backends use their own simulator Python environments; see
[lab/README.md](lab/README.md) for the saved 4096-env, batch-16384 profile.
Logs and checkpoints remain local under `lab/logs/` and `lab/mj_lab/logs/`
and are Git ignored. Existing mjlab checkpoints are reused.

## Deployment checkout

```bash
git fetch origin
git worktree add ../wheeled_bipedal_sdk sdk
# If sdk has no local branch yet: git worktree add -b sdk ../wheeled_bipedal_sdk origin/sdk
```

Training works without that checkout. Optional policy-transfer/reference/export
tools use `WHEELED_BIPEDAL_SDK_ROOT=/absolute/path/to/wheeled_bipedal_sdk`, or
automatically find a registered `sdk` worktree. The SDK README documents
standalone ONNX execution and sim2sim validation.

Branches have different directory contents. Develop each in its own worktree;
copy/cherry-pick selected shared asset changes rather than merging the two
branch tips wholesale. `backup/pre_sdk_split_20261216` preserves the complete
tracked tree before separation.
