#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python}"            # interpreter with mujoco + stable-baselines3 installed
export PYTHONPATH="$HERE/scripts${PYTHONPATH:+:$PYTHONPATH}"
L0=results/runs/ppo_L0_recovery_R5_v1/model_ppo_L0_recovery_R5_v1.zip
L1=results/runs/m4_L1_seed101/model_m4_L1_seed101.zip
L2=results/runs/m4_L2_seed101/model_m4_L2_seed101.zip
$PY -u scripts/eval_protocol.py --model $L2 --levels L2,L3,L4 --episodes 40 --tag m44_p2_L2ckpt_L234
$PY -u scripts/eval_protocol.py --model $L1 --levels L1,L2 --episodes 40 --tag m44_p2_L1ckpt_L12
$PY -u scripts/eval_protocol.py --model $L0 --levels L0,L2 --episodes 40 --tag m44_p2_L0ckpt_L02
$PY -u scripts/eval_protocol.py --expert --levels L0,L1,L2,L3,L4 --episodes 40 --tag m44_p2_expert_all
echo P2_DONE
