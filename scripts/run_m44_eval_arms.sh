#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python}"            # interpreter with mujoco + stable-baselines3 installed
export PYTHONPATH="$HERE/scripts${PYTHONPATH:+:$PYTHONPATH}"
# Evaluate every trained arm with the identical protocol (L2, 40 episodes per cell).

eval_arm() {  # $1 arm tag, $2 model path, $3 seed, $4 extra args
  if [ ! -f "$2" ]; then echo "MISSING $2"; return; fi
  $PY -u scripts/eval_protocol.py --model "$2" --levels L2 --episodes 40 \
     --tag "m44_arm_$1_s$3" $4
}

for S in 101 202 303; do
  eval_arm direct_L2   results/runs/m44_ppo_direct_L2_fixedfric_s$S/model_m44_ppo_direct_L2_fixedfric_s$S.zip $S ""
  eval_arm curric_L2   results/runs/m44_ppo_curric_L0L1L2_fixedfric_s$S/model_m44_ppo_curric_L0L1L2_fixedfric_s$S.zip $S ""
  eval_arm fricDR_L2   results/runs/m44_ppo_direct_L2_fricDR_s$S/model_m44_ppo_direct_L2_fricDR_s$S.zip $S ""
  eval_arm sac_L2      results/runs/m44_sac_direct_L2_s$S/model_m44_sac_direct_L2_s$S.zip $S ""
done

# Friction-shift evaluation: both friction arms on the SAME shifted distribution.
for S in 101 202 303; do
  if [ -f "results/runs/m44_ppo_direct_L2_fixedfric_s$S/model_m44_ppo_direct_L2_fixedfric_s$S.zip" ]; then
    $PY -u scripts/eval_protocol.py --model results/runs/m44_ppo_direct_L2_fixedfric_s$S/model_m44_ppo_direct_L2_fixedfric_s$S.zip \
       --levels L2 --episodes 40 --friction-lo 0.2 --friction-hi 0.8 --lateral-max-mm 2.0 \
       --tag "m44_armshift_fixed_s$S"
  fi
  if [ -f "results/runs/m44_ppo_direct_L2_fricDR_s$S/model_m44_ppo_direct_L2_fricDR_s$S.zip" ]; then
    $PY -u scripts/eval_protocol.py --model results/runs/m44_ppo_direct_L2_fricDR_s$S/model_m44_ppo_direct_L2_fricDR_s$S.zip \
       --levels L2 --episodes 40 --friction-lo 0.2 --friction-hi 0.8 --lateral-max-mm 2.0 \
       --tag "m44_armshift_dr_s$S"
  fi
done
echo EVAL_ARMS_DONE
