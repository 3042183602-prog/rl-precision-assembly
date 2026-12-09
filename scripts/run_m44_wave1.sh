#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python}"            # interpreter with mujoco + stable-baselines3 installed
export PYTHONPATH="$HERE/scripts${PYTHONPATH:+:$PYTHONPATH}"
# M4.4 wave 1: PPO direct-at-L2 vs geometric curriculum, fixed friction, 3 seeds each.
COMMON="--variant chamfer --reward-version R5 --n-envs 3 --no-subproc --eval-every 40000 --eval-episodes-during 6"

for S in 101 202 303; do
  nohup $PY -u scripts/train_rl.py $COMMON --level L2 --lateral-min 0 --lateral-max 0.002 \
    --timesteps 200000 --seed $S --out m44_ppo_direct_L2_fixedfric_s$S \
    > results/m44_train_direct_s$S.log 2>&1 &
done

for S in 101 202 303; do
  nohup bash -c " \
    $PY -u scripts/train_rl.py $COMMON --level L0 --lateral-min 0 --lateral-max 0.005 \
      --timesteps 80000 --seed $S --out m44_ppo_curric_s${S}_st1_L0 && \
    $PY -u scripts/train_rl.py $COMMON --level L1 --lateral-min 0 --lateral-max 0.003 \
      --timesteps 60000 --seed $S --resume results/runs/m44_ppo_curric_s${S}_st1_L0/model_m44_ppo_curric_s${S}_st1_L0.zip \
      --out m44_ppo_curric_s${S}_st2_L1 && \
    $PY -u scripts/train_rl.py $COMMON --level L2 --lateral-min 0 --lateral-max 0.002 \
      --timesteps 60000 --seed $S --resume results/runs/m44_ppo_curric_s${S}_st2_L1/model_m44_ppo_curric_s${S}_st2_L1.zip \
      --out m44_ppo_curric_L0L1L2_fixedfric_s${S}" \
    > results/m44_train_curric_s$S.log 2>&1 &
done
wait
echo WAVE1_DONE
