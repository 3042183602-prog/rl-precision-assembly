#!/usr/bin/env bash
set -e
CKPT="$1"
EPISODES="100"
TASK="Isaac-Factory-PegInsert-Direct-v0"
python -m isaaclab.scripts.reinforcement_learning.play \
  --task "$TASK" --headless --checkpoint "$CKPT" --num_episodes "$EPISODES" \
  2>&1 | tee "logs/eval_ckpt.txt"
