# 基于深度强化学习的机器人精密装配策略研究

本仓库是本科毕业设计项目的代码与实验结果，研究**接触密集的轴孔（peg-in-hole）精密装配**在
仿真中的强化学习求解，包含两套后端：

- **MuJoCo 数字孪生**（主链路）：ZERITH-H1 人形机器人单臂 + 平行夹爪的数字孪生，五级径向间隙
  （5000 / 3000 / 1000 / 500 / 250 µm），带倒角与直壁两种孔口；
- **Isaac Lab Factory 基线**：在官方 `IsaacContrib-Factory-PegInsert-Direct` 任务上用 512 并行环境
  训练 PPO，作为高吞吐基线。

两套仿真的任务、几何与判据**互不相同**，本仓库从不把两者的数字合并成同一项结论。

> **范围声明**：本仓库是**仿真中的几何装配任务强化学习**，不是视觉或 VLA 策略。策略观测包含
> MuJoCo 真值的销-孔误差与接触力/力矩（特权状态）。详见"研究现状与局限"。

## 核心成果（均已用原始结果文件核实）

| # | 成果 | 证据 |
|---|---|---|
| 1 | **零样本几何迁移到 0.25 mm 间隙**：在 1 mm 间隙上训练的 PPO 策略，直接在 0.5 mm 与 0.25 mm 上评估，每级 80 Episode 全部成功（共 240/240），未重训、未改判据 | `results/eval_protocol/m44_p2_L2ckpt_L234_summary.json` |
| 2 | **1 mm 间隙下几何课程是必需的**：直接训练 3 个种子共 0/240 成功；L0→L1→L2 课程 3 个种子 239/240（Fisher 精确检验 p = 2.6×10⁻¹²） | `results/m44_summary.md` |
| 3 | **摩擦域随机化**（每条臂 160 Episode，覆盖 μ ∈ [0.2, 1.0] 四个区间）：基线 **126/160（78.8%）**、弱 DR **160/160（100%）**、强 DR **151/160（94.4%）** | `results/mujoco/p4_*_friction40_summary.json` |
| 4 | **Isaac Lab Factory 基线**：512 并行环境、1500 epoch、98.3 M 帧，仿真吞吐中位数 **2107 FPS**（PPO 步进+更新中位数 1720 FPS，峰值 1996 FPS）；冻结检查点官方评估 **19/20（95%）** | `isaaclab/results/` |
| 5 | **Episode 独立性审计与修复**：定位并修复三处跨回合状态泄漏（伺服积分、IK 分支、摩擦写回），修复后 6/6 独立性检验通过，同种子可复现逐位一致的轨迹 | `results/audits/independence_check.json` |

## 实验设置（统一评估协议）

`scripts/eval_protocol.py` 是所有对比的唯一评估入口：

- 仅随机化初始横向偏移 U(0, 2) mm，摩擦固定在编译基线值；
- 使用**原始成功判据**（深度 ≥ 15 mm、横向 ≤ 间隙+0.5 mm、倾角 ≤ 5°、瞬时接触力 ≤ 30 N、最大穿透 ≤ 0.5 mm）；
- 每 (级别, 变体) 单元 **40 Episode**，逐 Episode 落盘 CSV。

## 结果一览

| 级别 | 间隙 | 策略 | 成功率 | 步数 p50 | 峰值力 p50 / max（带倒角） |
|---|---|---|---|---|---|
| L0 | 5000 µm | 本级训练 | 40/40 | 12 | 1.71 / 2.51 N |
| L1 | 3000 µm | 本级训练 | 40/40 | 12 | 0.00 / 0.00 N（无接触） |
| L2 | 1000 µm | 本级训练（正式评估） | 40/40 | 13 | 0.71 / 0.95 N |
| L3 | 500 µm | **冻结 L2 策略零样本** | 40/40 | 13 | 1.46 / 1.93 N |
| L4 | 250 µm | **冻结 L2 策略零样本** | 40/40 | 13 | 2.07 / 3.31 N |

接触质量需要**单独看**：直壁孔（无倒角）在 L3/L4 的峰值力最大达到 **29.4 / 29.6 N**，已贴近判据的
30 N 瞬时上限。因此"成功率 100%"不等于"低接触力装配"。

训练臂对照（各 3 种子、各 20 万步）：几何课程 **99.6%**、直接训练 **0%**、直接+摩擦 DR **66.7%**。
SAC 在 20 万步预算内不收敛（0/3 种子），60 万步（1 个种子）可收敛并在 L2/L3/L4 上 240/240。

## 安装与运行

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # Python 3.12, MuJoCo 3.3.7, SB3 2.9.2
python scripts/mdp_selftest.py    # 12/12
python scripts/reward_tests.py    # 19/19
python scripts/action_axis_test.py  # 18/18
python scripts/t1_independence_check.py  # 6/6
```

**机器人资产不随仓库分发**：ZERITH-H1 的 MJCF 与网格属厂商资产，因此依赖模型的脚本无法开箱运行。
文件布局与获取方式见 `assets/README.md`。

训练与评估命令见英文 README 的 *Installation and Quick Start*（命令与本仓库脚本一一对应）。

## 演示

两段真实 MuJoCo 回合的离屏渲染（各 3 个连续评估回合、5 fps 播放）：

![0.25 mm 带倒角](docs/assets/demo_L4_chamfer.gif)

![1 mm 带倒角](docs/assets/demo_L2_chamfer.gif)

## 仓库结构

`h1_assembly/` 环境与 MDP、`scripts/` 训练/评估/可视化/诊断入口、`isaaclab/` Isaac Lab 基线、
`experiments/` 实验矩阵、`results/` 评估产物、`docs/` 规格与里程碑报告、`tests/` 轻量检查。

## 研究现状与局限

- **仅仿真**：全部结论来自 MuJoCo 与 Isaac Lab，没有真机实验。
- **特权状态**：观测含仿真真值（销-孔误差、六维力）；项目内另有基于渲染 RGB 的估计器，实测横向
  误差 4.72 mm，远大于 0.25 mm 间隙，从未用于闭环。
- **紧间隙的接触力**：直壁孔在 L3/L4 峰值力接近判据上限，若论文主张"低接触力装配"需要引入力约束重训。
- **两套仿真不可混用**：MuJoCo 与 Isaac Lab 的任务/几何/判据不同，结论分别陈述。

详细的里程碑报告（含负结果）在 `docs/` 下。

## 致谢与许可

本项目依赖 MuJoCo（Apache-2.0）、Gymnasium（MIT）、Stable-Baselines3（MIT）、Isaac Lab（BSD-3-Clause，
仿真器受 NVIDIA EULA 约束）、rl_games（MIT）。ZERITH-H1 机器人模型为厂商数字孪生资产，未在本仓库分发。
本人编写的代码与文档以 MIT 许可发布，第三方代码与资产保留原许可。
