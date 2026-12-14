#!/usr/bin/env bash
# Train the current SAC++ (preset 'sacpp') on Isaac-Velocity-{Flat,Rough}-G1-v0 or the G1 parkour task
# (Isaac-Velocity-Parkour-G1-Hard-v0, needs the humanoid_parkour package; README) with the paper's budget:
# 50,000,896 env steps = 12,208 vector steps of 4096 envs (batch 16384 from preset 'sacpp'; 4 updates per vector step,
# FastTD3's IsaacLab default), an evaluation every 1200 vector steps. Logs go to $BENCH_OUT (metrics.csv, summary.json, agent_stats.jsonl,
# policy_final.pt, checkpoint_*.pt); without BENCH_OUT only models/ is written.
#
#   scripts/train_g1.sh flat 1            # Flat-G1, seed 1
#   scripts/train_g1.sh rough 2 --gamma 0.99   # Rough-G1, seed 2, one extra flag (flags override the preset)
#   scripts/train_g1.sh parkour 1         # G1 parkour (Hard), seed 1
#   scripts/train_g1.sh parkour 1 --buffer_size 640   # 16 GB GPU (e.g. RTX 5080): 2.6M replay, README
set -euo pipefail
TERRAIN="${1:?flat, rough or parkour}"; SEED="${2:?seed}"; shift 2
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$TERRAIN" in
  flat)  TASK=Isaac-Velocity-Flat-G1-v0;  EXTRA=() ;;
  # Rough: Triton 3.3 (torch 2.7) cannot compile the observation normaliser at obs dim 310; this flag works around it
  rough) TASK=Isaac-Velocity-Rough-G1-v0; EXTRA=(--sacppmh_obsnorm_persistent_reductions 0) ;;
  # Parkour (obs 310, same workaround). FastTD3 has no defaults for this id, so its G1 value of 4 updates per vector
  # step is given here (the RAL-SACPP A56 runs).
  parkour) TASK=Isaac-Velocity-Parkour-G1-Hard-v0
           EXTRA=(--num_updates 4 --sacppmh_obsnorm_persistent_reductions 0) ;;
  *) echo "terrain must be flat, rough or parkour" >&2; exit 2 ;;
esac
export BENCH_OUT="${BENCH_OUT:-$HERE/runs/${TASK}/seed${SEED}}"
mkdir -p "$BENCH_OUT"
cd "$BENCH_OUT"   # models/ lands next to the logs
exec python -u "$HERE/train.py" --algo sacpp --env_name "$TASK" --seed "$SEED" --exp_name sacpp \
  --num_envs 4096 --total_timesteps 12208 --eval_interval 1200 --save_interval 0 "${EXTRA[@]}" "$@"
