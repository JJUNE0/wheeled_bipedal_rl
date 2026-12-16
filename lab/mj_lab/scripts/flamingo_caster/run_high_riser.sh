#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  printf 'Usage: %s BASELINE_CHECKPOINT OUTPUT_DIR\n' "$0" >&2
  exit 2
fi
checkpoint="$(realpath -e "$1")"
mkdir -p "$2"
out="$(realpath "$2")"
mkdir -p "$out/checkpoints"
cd "$(dirname "$0")/../../../.."
export PYTHONPATH="$PWD/lab:$PWD/lab/common/sacpp${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=1
export BENCH_OUT="$out/bench"
py="${PYTHON_BIN:-python}"
"$py" -u -m mj_lab.scripts.flamingo_caster.smoke >"$out/smoke.log" 2>&1
"$py" -u lab/common/sacpp/train.py --algo sacpp --env-name mjlab:flamingo_caster_step \
  --exp-name high_riser_8kg_v2 --seed 42 --num-envs 384 --batch-size 2048 \
  --buffer-size 2048 --num-updates 2 --num-steps 5 --learning-starts 32 \
  --total-timesteps 8000 --eval-interval 800 --save-interval 800 \
  --warmstart-actor "$checkpoint" --actor-warmup-steps 200 \
  --save-dir "$out/checkpoints" --no-compile --amp-dtype fp16 \
  --sacppmh_replay_obs_host 0 >"$out/train.log" 2>&1
run=mjlab_flamingo_caster_step__high_riser_8kg_v2__42
"$py" -u -m mj_lab.scripts.flamingo_caster.evaluate_heights "$out/checkpoints/$run/${run}_final.pt" "$out/evaluation.csv" >"$out/evaluation.log" 2>&1
printf '0\n' >"$out/run.exit"
