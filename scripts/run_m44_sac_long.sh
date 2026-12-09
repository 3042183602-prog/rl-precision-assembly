#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python}"            # interpreter with mujoco + stable-baselines3 installed
export PYTHONPATH="$HERE/scripts${PYTHONPATH:+:$PYTHONPATH}"
# One bounded budget-extension probe: does SAC eventually learn with 3x the PPO budget?
nohup $PY -u scripts/train_rl.py --algo sac --variant chamfer --reward-version R5 --n-envs 3 --no-subproc \
  --level L2 --lateral-min 0 --lateral-max 0.002 --timesteps 600000 --seed 101 \
  --eval-every 60000 --eval-episodes-during 6 --out m44_sac_long_L2_s101 \
  > results/m44_train_saclong_s101.log 2>&1 &
echo LONG_SAC_LAUNCHED
