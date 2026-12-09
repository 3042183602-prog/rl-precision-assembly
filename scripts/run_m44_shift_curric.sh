#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python}"            # interpreter with mujoco + stable-baselines3 installed
export PYTHONPATH="$HERE/scripts${PYTHONPATH:+:$PYTHONPATH}"
for S in 101 202 303; do
  M=results/runs/m44_ppo_curric_L0L1L2_fixedfric_s$S/model_m44_ppo_curric_L0L1L2_fixedfric_s$S.zip
  if [ -f "$M" ]; then
    $PY -u scripts/eval_protocol.py --model $M --levels L2 --episodes 40 \
      --friction-lo 0.2 --friction-hi 0.8 --lateral-max-mm 2.0 --tag m44_armshift_curric_s$S
  fi
done
echo SHIFT_CURRIC_DONE
