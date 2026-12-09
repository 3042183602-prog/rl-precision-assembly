# H1 精密装配 DRL —— 本轮新增代码与实验说明

本目录是在 `zerith_h1_mujoco/`（ZERITH-H1-PRO 数字孪生，MuJoCo）之上为本科毕设
《基于人形机器人数字孪生的深度强化学习精密装配策略研究》新增的工程部分。
**未修改上游冻结资产**：`assets/upstream/` 的 MJCF/STL、`config/m2_2_1/*.yaml`、
`assets/scenes/*.xml`、`assets/objects/*.xml` 均保持原样；新增代码全部位于
`h1_assembly/` 与 `scripts/` 下的新文件。

## 1. 目录

| 路径 | 内容 |
|---|---|
| `h1_assembly/spec.py` | **MDP 规格的唯一真源**：动作/观测/成功/终止/奖励常量与量纲 |
| `h1_assembly/env.py` | Gymnasium 环境：6 维末端增量动作 + 笛卡尔伺服 + 穿透守卫 |
| `h1_assembly/perception.py` | 几何量、**六维力/力矩接口**、相机渲染视觉特征 |
| `h1_assembly/dr.py` | 域随机化配置（none / weak / strong / held_out） |
| `h1_assembly/curriculum.py` | 三阶段行为课程（搜索 → 粗对准 → 精插入）+ 升降级逻辑 |
| `scripts/env_factory.py` | 统一环境构造（单环境与 SB3 向量环境） |
| `scripts/mdp_selftest.py` | **MDP 验收自检 12 项**，并生成 `docs/MDP_SPEC.md` |
| `scripts/expert_baseline.py` | 传统控制 Expert 基线（同一 6 维动作接口） |
| `scripts/train_rl.py` | PPO / SAC 训练（SB3），含课程逐阶段训练与晋升门 |
| `scripts/eval_policy.py` | 统一评估：逐 episode CSV + 汇总 JSON |

## 2. 快速开始

```bash
cd ~/h1_thesis/zerith_h1_mujoco
export PYTHONPATH=~/h1_thesis/pylibs          # 隔离依赖，未污染 Isaac 环境
PY=~/IsaacLab/env_isaaclab/bin/python

# MDP 验收（必须 12/12 通过才可相信后续任何训练）
$PY scripts/mdp_selftest.py

# 传统控制基线
$PY scripts/expert_baseline.py --episodes 4 --levels L0,L1,L2,L3,L4 \
      --variants chamfer,flat --out results/expert --tag expert_main

# PPO（单档位）
$PY scripts/train_rl.py --algo ppo --level L0 --dr none --n-envs 10 \
      --timesteps 600000 --eval-episodes 10 --seed 0 --out ppo_flat_L0_s0

# PPO（三阶段课程）
$PY scripts/train_rl.py --algo ppo --curriculum --stages search,coarse,fine \
      --dr none --n-envs 10 --timesteps 1200000 --eval-episodes 10 --seed 0 \
      --out ppo_curriculum_s0

# SAC（相同观测/动作/奖励/测试集）
$PY scripts/train_rl.py --algo sac --level L0 --dr none --n-envs 6 \
      --timesteps 200000 --seed 0 --out sac_flat_L0_s0

# 统一评估（20 episode/单元格）
$PY scripts/eval_policy.py --algo ppo --model results/runs/ppo_curriculum_s0/model_ppo_curriculum_s0.zip \
      --levels L0,L2,L4 --variants chamfer,flat --dr held_out --episodes 20 --tag e1_ppo
```

## 3. 环境要点（为什么这样设计）

1. **动作是 6 维末端增量**（Δx,Δy,Δz,Δroll,Δpitch,Δyaw），经数值 IK 到 7 个关节位置伺服。
   上游 `m2_2_env.py` 用的是 8 维关节增量，不满足任务书要求，因此新写了 `h1_assembly/env.py`。
2. **动作是"相对实测位姿的增量"**，不是相对指令累加器。累加会让指令跑动手臂追不上。
3. **笛卡尔前馈补偿**：该臂位置伺服在负载下有数毫米的**确定性**下垂，纯 IK 无法消除；
   反馈环因伺服滞后会振荡（实测 kp≥0.3 就发散），所以用"测量→补偿偏置→再定位"的前馈标定
   （`_feedforward_converge`），reset 后 peg 横向偏差 0.018 mm、倾角 0.0°。
4. **六维力/力矩接口**：由真实接触求解器输出聚合到 peg 的力与力矩（tool/world 双坐标系）。
   上游 MJCF `nsensor=0`，所以这不是传感器元件读数，而是**接触力学的等效腕部 F/T**，报告中已说明。
5. **成功判据是几何的**：peg tip 低于孔口 ≥15 mm **且** 杆身在孔内（径向 ≤ 间隙+0.5 mm）**且**
   倾角 ≤5° **且** 接触力 ≤30 N **且** 穿透 ≤0.5 mm。不是"深度大于某个数"。
6. **穿透守卫**：刚性抓取焊接触允许手臂把 peg 硬压进夹具。没有守卫时会出现"压穿块体后
   横向误差为 0"的**伪成功**（实测过）。守卫把这种情形判为 `penetration` 失败。

## 4. 复现与产物

- 结果根目录：`results/`（`selftest/`、`expert/`、`runs/<tag>/`、`eval/`、`tb/<tag>/`）
- 每个训练 run 产出 `config.json`、`train_manifest.json`（含 checkpoint 的 SHA256）、
  `stage*_*.zip` 与 `model_<tag>.zip`。
- 每个评估产出 `*_episodes.csv` 与 `*_summary.json`。
- 随机性来源：`--seed`（环境 reset、DR 采样、SB3 初始化）。

## 5. 已知限制（不是 bug，是实测结果）

1. 该臂在伸展位姿的位置伺服刚度有限：静止保持时 tool 端有 1–3 mm 抖动/下垂。
2. 因此 L3/L4（径向间隙 0.5/0.25 mm）对倾角极敏感：`25 mm × tan(1°) ≈ 0.44 mm` 已超过
   L4 的 0.25 mm 间隙，属于几何上难以保证的区域。
3. 跨机器（本机 vs 训练服务器）动力学轨迹**不是逐位相同**（IK/BLAS 浮点路径差异），
   因此所有对比实验必须在同一台机器上完成。
