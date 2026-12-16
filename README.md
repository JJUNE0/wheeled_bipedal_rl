# Wheeled Bipedal RL — training

`main` manages training code and robot assets. Deployment code is maintained
in the independent [`robot_sdk`](https://github.com/JJUNE0/robot_sdk) repository.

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
and ONNX are versioned in `robot_sdk`.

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

Clone the SDK beside this repository:

```bash
git clone git@github.com:JJUNE0/robot_sdk.git ../robot_sdk
```

Optional policy-transfer/reference/export tools find `../robot_sdk` by default.
For another location, set
`WHEELED_BIPEDAL_SDK_ROOT=/absolute/path/to/robot_sdk`.
See the [SDK README](https://github.com/JJUNE0/robot_sdk#readme) for
standalone ONNX execution and sim2sim validation.

The repositories are managed independently; no Git submodule is registered.
Export selected policies/configurations to the SDK repository and maintain
shared asset changes explicitly. New deployment changes belong in `robot_sdk`.
This training repository keeps only the active `main` branch; retired branch
history was preserved in an external Git bundle before cleanup.
