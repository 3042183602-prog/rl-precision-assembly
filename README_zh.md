**中文** | [English](README.md)

# 基于深度强化学习的机器人精密装配策略研究

面向人形机器人的轴孔（peg-in-hole）**精密装配**强化学习代码与实验结果。仓库包含两套仿真后端：

- **MuJoCo 数字孪生（主链路）**：ZERITH-H1 人形机器人单臂 + 平行夹爪，五级径向间隙（5000 / 3000 / 1000 / 500 / 250 µm），
  每级提供带倒角与直壁两种孔口；
- **Isaac Lab Factory 基线**：官方 `IsaacContrib-Factory-PegInsert-Direct` 任务，512 并行环境训练 PPO，作为高吞吐基线。

两套仿真的**任务、几何与成功判据互不相同**，本仓库从不把两者的数字合并成同一项结论。

> **范围声明**：本仓库是**仿真中的几何装配任务强化学习**，不是视觉策略，也不是 VLA 策略。策略观测包含 MuJoCo 真值
> （销-孔误差、六维力/力矩），属于**特权状态强化学习**。详见"研究现状与局限"。

---

## 项目概述

**问题**：一个策略，配合课程学习与域随机化，能在接触密集的轴孔装配上走多远——当径向间隙从 5 mm（容易）逐步收紧到
0.25 mm（接近产线水平）？

**方法**：MuJoCo 数字孪生用刚体焊接固定销，对外提供 20 Hz 的六维末端位姿增量接口（由解析速率 Jacobian 控制实现），
返回 32 维观测与基于真实接触力计算的六维力/力矩。PPO（Stable-Baselines3）跨五个间隙等级训练；实验轴为**几何课程**、
**摩擦域随机化**与**初始位姿随机化**。另有一套 Isaac Lab Factory 任务，用 512 并行环境训练 PPO 并冻结检查点作为基线。

**状态**：环境、MDP、控制器、训练与评估链路均已完成并通过自检。一个在 **1 mm 间隙**上训练的策略，**零样本**解决了
**0.5 mm** 与 **0.25 mm** 间隙（三个等级合计 240/240 Episode），并且用 3 个种子证明了课程的**必要性**
（直接训练失败、课程成功）。

---

## 核心成果

| # | 成果 | 证据 |
|---|---|---|
| 1 | **零样本几何迁移到 0.25 mm 间隙**：在 1 mm 间隙上训练的 PPO 策略，在 0.5 mm 与 0.25 mm 上各 **40/40 + 40/40** Episode 全部成功，未重训、未改判据 | `results/eval_protocol/m44_p2_L2ckpt_L234_summary.json` |
| 2 | **1 mm 间隙下几何课程是必需的**：直接训练 3 个种子共 **0/240** 成功；L0→L1→L2 课程 3 个种子 **239/240**（Episode 级 Fisher 精确检验 p = 2.6×10⁻¹²） | `results/m44_summary.md` |
| 3 | **摩擦域随机化**（每条臂 160 Episode，覆盖 μ ∈ [0.2, 1.0] 四个区间）：基线 **126/160（78.8%）** → 弱 DR **160/160（100%）** → 强 DR **151/160（94.4%）** | `results/mujoco/p4_*_friction40_summary.json` |
| 4 | **Isaac Lab Factory PPO 基线**：512 并行环境、1500 epoch、**98,304,000** 帧；仿真吞吐中位数 **2107 FPS**（PPO 步进+更新中位数 1720 FPS、峰值 1996 FPS）；冻结检查点官方评估 **19/20（95%）** | `isaaclab/results/` |
| 5 | **Episode 独立性审计与修复**：定位三处跨回合状态泄漏（伺服积分、被接受的 IK 分支、摩擦随机化写回）；修复后 6/6 独立性检验通过，相同种子可复现逐位一致轨迹 | `results/audits/independence_check.json` |

接触质量需要**与成功率分开报告**，因为两者讲的是不同的故事——见"实验结果"。

---

## 系统架构

### MuJoCo 数字孪生（主链路）

```mermaid
flowchart LR
  A["ZERITH-H1 MJCF<br/>26 个受控关节"] --> B["peg_in_hole 场景<br/>L0..L4 五级间隙<br/>倒角 / 直壁两种孔口"]
  B --> C["MuJoCo 3.3.7<br/>20 Hz 控制、400 Hz 物理"]
  C --> D["AssemblyPerception<br/>射线投射测孔半径<br/>由接触计算六维力/力矩"]
  D --> E["32 维观测<br/>关节位置/速度、销-孔误差、<br/>六维力、销速度"]
  E --> F["PPO / SAC<br/>SB3 MlpPolicy [256,256]"]
  F --> G["六维末端增量"]
  G --> H["解析速率 Jacobian<br/>dq = J^T (J J^T + lambda^2 I)^-1 dpose"]
  H --> C
  C --> I["成功判据<br/>深度>=15 mm、横向<=间隙+0.5 mm、<br/>倾角<=5 度、力<=30 N、穿透<=0.5 mm"]
  I --> J["统一评估协议<br/>每单元 40 Episode，初始横向 U(0,2) mm"]
```

### Isaac Lab Factory 基线

```mermaid
flowchart LR
  A["Isaac Lab 3.0.0<br/>IsaacContrib-Factory-PegInsert-Direct"] --> B["512 并行环境<br/>128 步 rollout"]
  B --> C["rl_games PPO<br/>a2c_continuous"]
  C --> D["1500 epoch<br/>9830 万帧"]
  D --> E["冻结检查点<br/>SHA256 6c0a3602..."]
  E --> F["官方 player + env 层成功计数<br/>19/20 = 95%，11/11"]
```

---

## 实验结果

以下所有数字都来自 `results/` 中已提交的 JSON/CSV 产物。所有评估使用同一协议（`scripts/eval_protocol.py`）：
仅随机化初始横向偏移 U(0, 2) mm、摩擦固定在编译基线值、策略确定性推理、**每 (级别, 变体) 单元 40 Episode**、
使用**原始成功判据**、逐 Episode 落盘 CSV。

### 1. MDP / 环境自检

| 自检 | 结果 |
|---|---|
| MDP 自检（`scripts/mdp_selftest.py`） | **12/12** 通过，含六维力/力矩接口响应（0.00 → 41.35 N / N·m） |
| 奖励函数测试（`scripts/reward_tests.py`） | **19/19** 断言通过（覆盖奖励版本 R1–R6） |
| 动作语义测试（`scripts/action_axis_test.py`） | **18/18** 通过（轴响应单调、无关节限位截断、Jacobian 条件数 ≤ 14.2） |
| Episode 独立性（`scripts/t1_independence_check.py`） | **6/6** 通过 |

### 2. 课程学习与分级评估（MuJoCo）

| 级别 | 径向间隙 | 策略 | 成功率 | Wilson 95% | 步数 p50 | 峰值力 p50 / max |
|---|---|---|---|---|---|---|
| L0 | 5000 µm | 本级训练 | **40/40** | [0.912, 1.000] | 12 | 1.71 / 2.51 N |
| L1 | 3000 µm | 本级训练 | **40/40** | [0.912, 1.000] | 12 | 0.00 / 0.00 N（全程无接触） |
| L2 | 1000 µm | 本级训练（正式评估） | **40/40** | [0.912, 1.000] | 13 | 0.71 / 0.95 N |
| L3 | 500 µm | **冻结 L2 策略零样本** | **40/40** | [0.912, 1.000] | 13 | 1.46 / 1.93 N |
| L4 | 250 µm | **冻结 L2 策略零样本** | **40/40** | [0.912, 1.000] | 13 | 2.07 / 3.31 N |

上表每行是 40 个带倒角孔的 Episode；直壁（无倒角）变体在产物中同样全部 40/40。

### 3. 课程阶段之间的几何迁移

同一批冻结检查点在下一级上的评估（每单元 40 Episode）：

| 检查点 | 评估级别 | 带倒角 | 直壁 | 解读 |
|---|---|---|---|---|
| L0 策略 | L2 | **5/40** | **0/40** | 5 mm 间隙的技能无法迁移到 1 mm |
| L1 策略 | L2 | **40/40** | **40/40** | 3 mm 间隙的技能可以迁移 |
| L2 策略 | L3 | **40/40** | **40/40** | 迁移在间隙收紧 2 倍后仍成立 |
| L2 策略 | L4 | **40/40** | **40/40** | 迁移在间隙收紧 4 倍后仍成立 |

### 4. 接触质量（与成功率分开报告）

| 级别 | 峰值力 p50（倒角 / 直壁） | 峰值力 max（倒角 / 直壁） | 力积分 p50（倒角 / 直壁） | 终止横向误差 p50（倒角 / 直壁） |
|---|---|---|---|---|
| L2 | 0.71 / 0.68 N | 0.95 / 0.91 N | 0.065 / 0.063 N·s | 1.11 / 1.10 mm（容差 1.50） |
| L3 | 1.46 / 14.21 N | 1.93 / **29.39 N** | 0.119 / 0.881 N·s | 0.76 / 0.64 mm（容差 1.00） |
| L4 | 2.07 / 12.08 N | 3.31 / **29.56 N** | 0.166 / 0.821 N·s | 0.58 / 0.38 mm（容差 0.75） |

带倒角孔以极轻接触进入；**直壁孔（没有倒角引导）进入时的接触力可达约 30 N**，正好等于成功判据使用的瞬时力上限。
因此**只看成功率会高估直壁孔方案的质量**。

![接触质量](results/figures/fig2_contact_quality.png)

![分级成功率](results/figures/fig1_success_by_level.png)

![力与深度时序](results/figures/fig3_force_depth_traces.png)

### 5. 几何课程 vs 直接训练（各 3 种子、各 20 万步）

| 实验臂 | 训练方式 | 种子 | 成功率（每种子 80 Episode） | 逐种子 |
|---|---|---|---|---|
| `curric` | L0 → L1 → L2（8 万 / 6 万 / 6 万步） | 3 | **99.6%** | 1.000 / 1.000 / 0.988 |
| `direct` | 直接在 L2 从零训练 | 3 | **0.0%** | 0.000 / 0.000 / 0.000 |
| `direct + 摩擦 DR` | 直接在 L2，μ ~ U(0.2, 0.8) | 3 | **66.7%** | 1.000 / 1.000 / 0.000 |

![训练曲线](results/figures/fig4_training_curves.png)

### 6. 摩擦域随机化（每臂 160 Episode，4 个摩擦区间）

| 实验臂 | 成功 | 成功率 |
|---|---|---|
| 基线（无 DR） | **126/160** | 78.8% |
| 弱 DR | **160/160** | 100% |
| 强 DR | **151/160** | 94.4% |

### 7. PPO vs SAC 与特权脚本专家

| 方法 | L2 | L3 | L4 | 说明 |
|---|---|---|---|---|
| PPO（冻结 L2 策略，累计 18.4 万步） | 40/40 | 40/40 | 40/40 | 倒角孔上接触力最低 |
| SAC，20 万步（3 种子） | 0/240 | — | — | 在该预算内未收敛 |
| SAC，60 万步（1 种子） | 40/40 | 40/40 | 40/40 | 约 24 万步越过门槛；L4 峰值力 max 9.82 N |
| 特权脚本专家 | 0/40 | 0/40 | 0/40 | 5 mm / 3 mm 可行，≤1 mm 失效 |
| 零动作对照 | 0/40 | — | — | 无接触、无深度、超时 |

![PPO vs SAC](results/figures/fig6_ppo_vs_sac_levels.png)

### 8. Isaac Lab Factory 基线（512 并行环境）

| 指标 | 数值 | 来源 |
|---|---|---|
| 任务 | `IsaacContrib-Factory-PegInsert-Direct`（Isaac Lab 3.0.0） | `isaaclab/configs/env.yaml` |
| 并行环境数 | **512** | `isaaclab/results/factory_training_metrics.json` |
| 训练规模 | 1500 epoch × 512 环境 × 128 步 = **98,304,000 帧** | 同上 |
| 仿真吞吐 | 中位数 **2107 FPS**，均值 2084 FPS（n = 1500 epoch） | TensorBoard 标量 |
| PPO 步进+更新吞吐 | 中位数 **1720 FPS**，峰值 **1996 FPS** | TensorBoard 标量 |
| 平均回合回报 | 37.5 → **376.8** | TensorBoard 标量 |
| 冻结策略官方评估 | **19/20 = 95%**（平均回报 368.59，每个 Episode 149 步） | `isaaclab/results/evaluation_20.json` |
| 冻结策略第二次评估 | **11/11 = 100%** | `isaaclab/results/m3_1_eval_formal_11.log` |

---

## 演示

以下是冻结 L2 策略在 MuJoCo 中的**真实回合离屏渲染**（不是手绘、不是静态渲染图）。每段为 3 个连续评估回合，
5 fps 播放。

**0.25 mm 间隙、带倒角孔（来自 1 mm 策略的零样本）：**

![0.25 mm 带倒角演示](docs/assets/demo_L4_chamfer.gif)

**1 mm 间隙、带倒角孔：**

![1 mm 带倒角演示](docs/assets/demo_L2_chamfer.gif)

重新生成：

```bash
MUJOCO_GL=egl python scripts/make_demo_video.py \
    --model <checkpoint.zip> --levels L2,L3,L4 --variant chamfer --episodes 3 --fps 5
```

Isaac Lab Factory 成功回合（149 个控制步、256×256 相机）：`isaaclab/results/ppo_success_ep000.mp4`。

---

## 安装与快速开始

### 依赖版本

| 组件 | 使用的版本 |
|---|---|
| Python | 3.12.13 |
| MuJoCo | 3.3.7 |
| Gymnasium | 1.1.1 |
| Stable-Baselines3 | 2.9.2 |
| PyTorch | 2.11.0+cu128（也可纯 CPU 评估） |
| NumPy | 1.26+（兼容 2.x） |
| Isaac Lab（独立子系统） | 3.0.0 + Isaac Sim 4.x + `rl_games` 1.6.x |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 机器人资产不随仓库分发

ZERITH-H1 的 MJCF 模型与网格属于厂商资产，**不在本仓库中**，因此依赖模型的脚本无法开箱运行。
`assets/README.md` 说明了期望的文件布局与获取方式；本仓库没有任何东西可以替代厂商模型。

### 已被自检覆盖的命令

```bash
# 环境 / MDP 自检（需要机器人资产）
python scripts/mdp_selftest.py
python scripts/reward_tests.py
python scripts/action_axis_test.py
python scripts/t1_independence_check.py

# 在单个级别训练（PPO，3 个进程内环境，20 万步）
python scripts/train_rl.py --level L2 --lateral-min 0 --lateral-max 0.002 \
    --timesteps 200000 --seed 101 --out my_l2 --no-subproc

# 几何课程（L0 -> L1 -> L2）
python scripts/train_rl.py --level L0 --lateral-max 0.005 --timesteps 80000 --seed 101 --out c1 --no-subproc
python scripts/train_rl.py --level L1 --lateral-max 0.003 --timesteps 60000 --seed 101 \
    --resume results/runs/c1/model_c1.zip --out c2 --no-subproc
python scripts/train_rl.py --level L2 --lateral-max 0.002 --timesteps 60000 --seed 101 \
    --resume results/runs/c2/model_c2.zip --out c3 --no-subproc

# 统一评估：每 (级别, 变体) 单元 40 Episode
python scripts/eval_protocol.py --model <checkpoint.zip> --levels L2,L3,L4 \
    --episodes 40 --tag my_eval

# 由评估产物生成图与演示视频
python scripts/make_final_figures.py
MUJOCO_GL=egl python scripts/make_demo_video.py --model <checkpoint.zip> \
    --levels L2,L3,L4 --episodes 3 --fps 5

# 部署层面的轻量检查（无需 GPU、无需机器人资产）
python -m pytest tests -q      # 102 passed
```

### Isaac Lab Factory 基线

见 [`isaaclab/README.md`](isaaclab/README.md)：需要 Isaac Sim / Isaac Lab，用 `rl_games` 复现 512 环境训练，
并用官方 player 评估冻结检查点。它与 MuJoCo 孪生是**两个不同的环境**，其数字从不与 MuJoCo 结果混用。

---

## 仓库结构

```text
.
├── h1_assembly/            环境包：MDP、感知、奖励、域随机化
├── scripts/                训练 / 评估 / 可视化 / 诊断入口（扁平，实际使用的布局）
├── config/ configs/        MuJoCo 场景与环境配置
├── isaaclab/               Isaac Lab Factory 基线：配置、脚本、评估产物
├── experiments/            实验矩阵：每个实验跑了什么、多少种子、多少预算
├── results/                评估产物：逐 Episode CSV、汇总 JSON、图、审计
├── docs/                   MDP 规格、里程碑报告、毕设报告
├── tests/                  轻量导入与一致性检查
└── assets/                 资产策略说明（机器人资产不分发）
```

`scripts/` 刻意保持扁平：多个模块通过 `sys.path` 技巧互相导入，与真实研究环境一致；拆成子包会破坏已提交的命令。
状态、动作与奖励的契约定义见 `docs/MDP_SPEC.md`。

---

## 研究现状与局限

**已证明的**：从 1 mm 间隙上训练的策略出发，在 0.25 mm 间隙上完成接触密集装配；有明确成功判据、逐 Episode 评估协议，
并且**如实报告负结果**（直接训练失败、特权脚本专家在 ≤1 mm 失效、SAC 需要约 3 倍预算）。

**没有做到的**：

- **只有仿真真值**：观测中的销-孔误差与接触力/力矩来自 MuJoCo，属于**特权状态强化学习**，不是视觉或 VLA 策略。
  项目内另有一个基于渲染 RGB 的估计器，实测横向误差 4.72 mm，远大于 0.25 mm 的间隙，从未用于闭环。
- **紧间隙下的接触力**：直壁孔在 0.5 / 0.25 mm 上峰值力可达约 30 N（判据的瞬时上限），若要称之为"轻接触装配"，
  需要引入力约束的奖励重训。
- **每级只有单一训练种子**：原始 L0/L1/L2 课程每级 1 个种子；3 种子对照只存在于独立的课程 vs 直接实验臂。
- **两个仿真器、两个任务**：MuJoCo 与 Isaac Lab 的结果来自不同环境，从不合并成单一结论。
- **没有真机**：全部结论来自仿真。

详细的里程碑报告（含负结果）在 [`docs/`](docs/) 下。

---

## 致谢与许可

本项目基于以下第三方软件与资产，它们各自保留原有许可：

- **MuJoCo**（DeepMind）— Apache-2.0；
- **Gymnasium**（Farama Foundation）— MIT；
- **Stable-Baselines3** — MIT；
- **Isaac Lab / Isaac Sim**（NVIDIA）— Isaac Lab 为 BSD-3-Clause，仿真器受 Isaac Sim EULA 约束；
- **rl_games** — MIT；
- **ZERITH-H1 机器人模型** — 厂商数字孪生资产，**不在本仓库分发**。

本仓库中由作者编写的代码（`h1_assembly/` 包、`scripts/` 工具链）与文档以 MIT 许可发布，见 [LICENSE](LICENSE)。
第三方代码与资产保留其原始许可。
