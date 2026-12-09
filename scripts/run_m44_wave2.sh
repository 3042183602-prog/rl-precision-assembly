#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python}"            # interpreter with mujoco + stable-baselines3 installed
export PYTHONPATH="$HERE/scripts${PYTHONPATH:+:$PYTHONPATH}"
# M4.4 wave 2: friction-DR PPO arm + SAC arm, 3 seeds each, same total budget.
COMMON="--variant chamfer --reward-version R5 --n-envs 3 --no-subproc --eval-every 40000 --eval-episodes-during 6"

for S in 101 202 303; do
  nohup $PY -u scripts/train_rl.py $COMMON --level L2 --lateral-min 0 --lateral-max 0.002 \
    --friction-lo 0.2 --friction-hi 0.8 --timesteps 200000 --seed $S \
    --out m44_ppo_direct_L2_fricDR_s$S > results/m44_train_dr_s$S.log 2>&1 &
done

for S in 101 202 303; do
  nohup $PY -u scripts/train_rl.py $COMMON --algo sac --level L2 --lateral-min 0 --lateral-max 0.002 \
    --timesteps 200000 --seed $S \
    --out m44_sac_direct_L2_s$S > results/m44_train_sac_s$S.log 2>&1 &
done
wait
echo WAVE2_DONE
