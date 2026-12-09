#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python}"            # interpreter with mujoco + stable-baselines3 installed
export PYTHONPATH="$HERE/scripts${PYTHONPATH:+:$PYTHONPATH}"
# SAC under the SAME curriculum and budget as the PPO curriculum arm.
COMMON="--algo sac --variant chamfer --reward-version R5 --n-envs 3 --no-subproc --eval-every 40000 --eval-episodes-during 6"
for S in 101 202 303; do
  nohup bash -c " \
    $PY -u scripts/train_rl.py $COMMON --level L0 --lateral-min 0 --lateral-max 0.005 \
      --timesteps 80000 --seed $S --out m44_sac_curric_s${S}_st1_L0 && \
    $PY -u scripts/train_rl.py $COMMON --level L1 --lateral-min 0 --lateral-max 0.003 \
      --timesteps 60000 --seed $S --resume results/runs/m44_sac_curric_s${S}_st1_L0/model_m44_sac_curric_s${S}_st1_L0.zip \
      --out m44_sac_curric_s${S}_st2_L1 && \
    $PY -u scripts/train_rl.py $COMMON --level L2 --lateral-min 0 --lateral-max 0.002 \
      --timesteps 60000 --seed $S --resume results/runs/m44_sac_curric_s${S}_st2_L1/model_m44_sac_curric_s${S}_st2_L1.zip \
      --out m44_sac_curric_L0L1L2_s${S}" \
    > results/m44_train_saccurric_s$S.log 2>&1 &
done
wait
echo SAC_CURRIC_DONE
