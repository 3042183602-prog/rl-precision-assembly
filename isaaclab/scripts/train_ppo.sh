#!/usr/bin/env bash
set -e
TASK="Isaac-Factory-PegInsert-Direct-v0"
NUM_ENVS="64"
MAX_ITER="500"
SEED="0"
python -m isaaclab.scripts.reinforcement_learning.train \
  --task "$TASK" --headless \
  --num_envs "$NUM_ENVS" --max_iterations "$MAX_ITER" --seed "$SEED" \
  --video --video_length 200 --video_interval 20000 \
  agent=rl_games_factory_peg_insert 2>&1 | tee "logs/train_seed_$SEED.txt"
