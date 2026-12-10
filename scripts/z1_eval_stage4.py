#!/usr/bin/env python
"""End-to-end formal evaluation for the stage-4 attempt, from the ORIGINAL reset.

This is deliberately a separate evaluator from the historical z1_eval.py so the failed stage-4
round cannot overwrite the previous round's artifacts.  Every episode starts with env.reset()
in its original state (reset_mode='original'), stage 4 and the frozen success predicate.
N=30 fixed seeds, deterministic PPO, DR off and on reported separately.  The scripted expert is
an environment-feasibility reference only and is never counted as a DRL success.
"""
from __future__ import annotations
import csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
os.environ.setdefault("MUJOCO_GL","egl")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from stable_baselines3 import PPO
from z1_env import Z1PickPlaceEnv, GOAL_TOL_XY_M, GOAL_TOL_Z_M
from z1_eval import PPOPolicy, ScriptedPolicy, wilson_interval

N=30
SEED_BASE=9000
OUT=ROOT/'results/z1_eval'/'stage4_failed'
OUT.mkdir(parents=True,exist_ok=True)


def failure_phase(st, success, grasped, max_lift_mm, min_goal_dist_mm, released, goal_rest_z):
    if success: return 'success'
    if not grasped: return 'approach'
    if max_lift_mm < 50.0: return 'grasp'
    if min_goal_dist_mm > 1000.0*GOAL_TOL_XY_M: return 'transport'
    if abs(float(st['obj_pos'][2])-goal_rest_z) > GOAL_TOL_Z_M: return 'lower'
    if not released: return 'release'
    return 'settle'


def run_episode(env, policy, seed, dr):
    obs, info = env.reset(seed=int(seed), options={'stage':4,'domain_randomisation':bool(dr)})
    policy.reset(env)
    ret=0.0; steps=0; max_lift=-1e9; max_z=-1e9; min_gd=1e9; peak=0.0; grasped=False
    while True:
        a=policy.act(env,obs)
        obs,r,te,tr,info=env.step(a)
        ret+=float(r); steps+=1
        st=env._status()
        max_lift=max(max_lift,1000.0*float(st['lift']))
        max_z=max(max_z,float(st['obj_pos'][2]))
        min_gd=min(min_gd,1000.0*float(st['goal_dist']))
        peak=max(peak,float(st['force_total']))
        if st['both_pads_contact']: grasped=True
        if te or tr: break
    st=env._status()
    success=bool(info.get('success',False))
    term='success' if success else (info.get('failure') or ('truncated' if tr else 'other'))
    xye=1000.0*float(np.linalg.norm(np.asarray(st['obj_pos'][:2])-np.asarray(env.goal_xy)))
    ze=1000.0*abs(float(st['obj_pos'][2])-float(env.goal_rest_z))
    return {'seed':int(seed),'domain_randomisation':bool(dr),'success':success,
            'termination':term,'failure_phase':failure_phase(st,success,grasped,max_lift,min_gd,bool(st['released']),float(env.goal_rest_z)),
            'steps':int(steps),'return':float(ret),'max_lift_mm':float(max_lift),
            'lowering_mm':1000.0*(max_z-float(st['obj_pos'][2])),
            'final_xy_error_mm':xye,'final_z_error_mm':ze,'final_obj_x':float(st['obj_pos'][0]),
            'final_obj_y':float(st['obj_pos'][1]),'final_obj_z':float(st['obj_pos'][2]),
            'final_speed_mps':float(st['speed']),'final_ang_speed_radps':float(st['ang_speed']),
            'tilt_deg':float(st['tilt_deg']),'opening_mm':1000.0*float(st['opening']),
            'released':bool(st['released']),'on_goal_pad':bool(st['on_goal_pad']),
            'peak_contact_force_n':float(peak),'grasped':bool(grasped)}


def summarize(rows):
    n=len(rows); k=sum(r['success'] for r in rows); lo,hi=wilson_interval(k,n)
    phases={}
    for r in rows: phases[r['failure_phase']]=phases.get(r['failure_phase'],0)+1
    return {'episodes':n,'successes':k,'success_rate':k/n if n else 0.0,
            'wilson95_low':lo,'wilson95_high':hi,
            'return_mean':float(np.mean([r['return'] for r in rows])) if rows else 0.0,
            'steps_mean':float(np.mean([r['steps'] for r in rows])) if rows else 0.0,
            'max_lift_mm_mean':float(np.mean([r['max_lift_mm'] for r in rows])) if rows else 0.0,
            'lowering_mm_mean':float(np.mean([r['lowering_mm'] for r in rows])) if rows else 0.0,
            'final_xy_error_mm_mean':float(np.mean([r['final_xy_error_mm'] for r in rows])) if rows else 0.0,
            'final_z_error_mm_mean':float(np.mean([r['final_z_error_mm'] for r in rows])) if rows else 0.0,
            'final_speed_mps_mean':float(np.mean([r['final_speed_mps'] for r in rows])) if rows else 0.0,
            'tilt_deg_mean':float(np.mean([r['tilt_deg'] for r in rows])) if rows else 0.0,
            'opening_mm_mean':float(np.mean([r['opening_mm'] for r in rows])) if rows else 0.0,
            'release_rate':float(np.mean([r['released'] for r in rows])) if rows else 0.0,
            'on_goal_pad_rate':float(np.mean([r['on_goal_pad'] for r in rows])) if rows else 0.0,
            'peak_contact_force_n_max':float(np.max([r['peak_contact_force_n'] for r in rows])) if rows else 0.0,
            'failure_phase_counts':phases,'terminations':{t:sum(1 for r in rows if r['termination']==t) for t in sorted({r['termination'] for r in rows})}}


def main():
    env=Z1PickPlaceEnv(stage=4,domain_randomisation=False,reward_version='r1')
    policies=[]
    for s in (0,2):
        p3=ROOT/f'results/z1_runs/ppo_curriculum_seed{s}/model_ppo_curriculum_seed{s}_stage3_best.zip'
        p4a=ROOT/f'results/z1_runs/ppo_stage4a_seed{s}/model_ppo_stage4a_seed{s}_best.zip'
        policies.append((f'stage3_seed{s}',PPOPolicy(PPO.load(str(p3),device='cpu'),p3),'stage3_original'))
        policies.append((f'stage4a_seed{s}',PPOPolicy(PPO.load(str(p4a),device='cpu'),p4a),'stage4a'))
    policies.append(('stage4b_seed0',None,'stage4b_NOT_RUN'))
    policies.append(('stage4b_seed2',None,'stage4b_NOT_RUN'))
    policies.append(('scripted_expert',ScriptedPolicy(),'scripted_reference'))
    allrows=[]; summary={}
    for label,pol,kind in policies:
        if pol is None:
            summary[label]={'status':'NOT RUN: G3 failed, stage 4b training was not started'}
            continue
        summary[label]={'kind':kind,'conditions':{}}
        for dr in (False,True):
            rows=[]
            for i in range(N):
                seed=SEED_BASE+1000*4+i
                rows.append(run_episode(env,pol,seed,dr))
            key='pose_dr' if dr else 'nominal'
            summary[label]['conditions'][key]=summarize(rows)
            for r in rows:
                r.update({'policy':label,'policy_kind':kind,'condition':key})
                allrows.append(r)
            print(f"{label:18s} {key:8s} {summary[label]['conditions'][key]['successes']:2d}/{N}  "
                  f"z_err {summary[label]['conditions'][key]['final_z_error_mm_mean']:6.1f} mm  "
                  f"lower {summary[label]['conditions'][key]['lowering_mm_mean']:6.1f} mm",flush=True)
    fields=['policy','policy_kind','condition','seed','domain_randomisation','success','termination','failure_phase','steps','return','max_lift_mm','lowering_mm','final_xy_error_mm','final_z_error_mm','final_obj_x','final_obj_y','final_obj_z','final_speed_mps','final_ang_speed_radps','tilt_deg','opening_mm','released','on_goal_pad','peak_contact_force_n','grasped']
    with open(OUT/'per_episode.csv','w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        for r in allrows: w.writerow(r)
    payload={'protocol':{'episodes_per_policy_condition':N,'deterministic':True,
                         'seeds':'9000 + 1000*4 + i, i=0..29','stage':4,
                         'original_reset':True,'domain_randomisation_levels':['nominal','pose_dr'],
                         'success_predicate':'frozen original stage-4 predicate',
                         'stage4b':'NOT RUN because gate G3 failed'},
             'comparison':summary,'wall_seconds':None,'rows':len(allrows)}
    payload['wall_seconds']=round(time.time()-time.time(),3)
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2,default=str)+chr(10))
    lines=['# Stage-4 end-to-end evaluation from the ORIGINAL reset','',
           'N=30 fixed seeds per policy/condition; deterministic; original frozen success predicate.',
           'The scripted expert is an environment-feasibility reference, not a DRL success.','',
           '| Policy | Condition | Success | Wilson 95% | Final z error (mm) | Lowering (mm) | Released | Failure phases |',
           '|---|---|---|---|---|---|---|---|']
    for label,pol,kind in policies:
        if pol is None:
            lines.append(f'| {label} | - | NOT RUN | - | - | - | - | G3 failed |'); continue
        for key in ('nominal','pose_dr'):
            s=summary[label]['conditions'][key]
            lines.append('| %s | %s | %d/%d (%.1f%%) | [%.1f, %.1f] | %.1f | %.1f | %.0f%% | %s |' % (
                label,key,s['successes'],s['episodes'],100*s['success_rate'],100*s['wilson95_low'],
                100*s['wilson95_high'],s['final_z_error_mm_mean'],s['lowering_mm_mean'],
                100*s['release_rate'],json.dumps(s['failure_phase_counts'],sort_keys=True)))
    (OUT/'comparison_table.md').write_text(chr(10).join(lines)+chr(10))
    print('wrote',OUT)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
