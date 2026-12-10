#!/usr/bin/env python
"""Retry seed 1 stage 3 from its stage-2 checkpoint using the ORIGINAL stage-3 config.

The previous curriculum run produced a stage-3 seed-1 checkpoint that evaluated 0/8.  This
script does exactly what the audit requested: PPO.load(stage2_best), train 50,000 new steps on
stage 3 with the original hyperparameters (lr 3e-4, n_steps 1024, batch 256, 10 epochs,
ent_coef 0.005), then evaluate 8 deterministic held-out episodes with DR on.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from z1_env import Z1PickPlaceEnv
from z1_train_ppo import evaluate_deterministic, EpisodeStatsCallback
from z1_env import STAGE_NAMES

seed=1
init=ROOT/'results/z1_runs/ppo_curriculum_seed1/model_ppo_curriculum_seed1_stage2_best.zip'
out=ROOT/'results/z1_runs/ppo_curriculum_seed1_retry_stage3'
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(3); torch.manual_seed(seed); np.random.seed(seed)
env=Z1PickPlaceEnv(stage=3,domain_randomisation=True)
venv=DummyVecEnv([lambda: env])
model=PPO.load(str(init),env=venv,device='cpu'); model.set_random_seed(seed)
start=int(model.num_timesteps); target=start+50000
cb=EpisodeStatsCallback(out/'train_episodes.csv')
t0=time.time()
while int(model.num_timesteps)<target:
    model.learn(total_timesteps=min(10000,target-int(model.num_timesteps)),
                reset_num_timesteps=False,callback=cb,progress_bar=False)
model.save(str(out/'model_retry_stage3_final'))
seeds=[833100+k for k in range(8)]
res=evaluate_deterministic(model,env,3,seeds,True)
manifest={'seed':seed,'init_from':str(init),'init_num_timesteps':start,
          'new_env_steps':int(model.num_timesteps)-start,'wall_seconds':round(time.time()-t0,2),
          'config':'original stage-3 config (lr 3e-4, n_steps 1024, batch 256, n_epochs 10, ent_coef 0.005)',
          'eval':res}
(out/'train_manifest.json').write_text(json.dumps(manifest,indent=2,default=str)+chr(10))
cb._on_training_end()
print(json.dumps(manifest,indent=2,default=str))
