# 通宵自主执行完成报告 —— ZERITH-H1 数字孪生 DRL 精密装配

**课题**：基于人形机器人数字孪生的深度强化学习精密装配策略研究
**执行时间**：2026-12-07 20:26 → 22:30（本地），全程在 训练服务器 上运行

> 真实性声明：本报告只写**实际运行过**的东西。没有跑的训练不写成功率，没实现的模块不标 PASS。
> 所有成功率都来自 `results/eval/*_episodes.csv` 的逐 episode 记录，可复算。

---

## 总表（12 问速览）

| # | 问题 | 状态 | 关键数字 |
|---|---|---|---|
| 1 | H1 是否成功部署到 训练服务器？ | **PASS** | 工作副本 166 MB，隔离依赖 385 MB，未动系统 Python |
| 2 | 仿真环境是否正常？ | **PASS** | MDP 自检 **12/12**（本机与服务器均通过） |
| 3 | 六维力/力矩接口是否真正可用？ | **PASS**（附说明） | 接触力聚合 F/T，\|wrench\| 0 → **102.1** N·m |
| 4 | MDP 是否冻结并通过测试？ | **PASS** | `docs/MDP_SPEC.md` 由代码生成；12 项断言全过 |
| 5 | Expert 是否完成？ | **PASS** | 40 Episode **30/40 = 0.750** |
| 6 | PPO 是否真正开始训练？训练到多少步？ | **PARTIAL** | 7 个 run、累计约 **1.44 M** 步；单 run 最大 **251 904** 步；**成功率 0/60** |
| 7 | SAC 是否完成实现和训练？ | **PARTIAL** | 已实现并训练 **150 000** 步；**成功率 0/10** |
| 8 | 课程学习是否实现？ | **PARTIAL** | 已实现+单元测试+晋升门真实生效（3 次在 stage 1 被拦下）；**无成功阶段** |
| 9 | 域随机化是否实现？ | **PASS** | none/weak/strong/held_out 四档，取值域已被自检验证 |
| 10 | 完成了哪些真实评估？ | **PARTIAL** | E1/E2/E3/E4 均已跑；但被评策略成功率为 0，对比无区分度 |
| 11 | 当前实际成功率是多少？ | — | **Expert 0.750（30/40）；PPO 0.000（0/60）；SAC 0.000（0/10）** |
| 12 | 还缺什么才能达到毕设验收？ | **BLOCKED** | 见 §12：核心缺口是"策略能学会插入" |

---

## 0. 执行环境（实测）

| 项 | 实测值 |
|---|---|
| 训练主机 | 单机 Linux 工作站（24 核 CPU + RTX PRO 6000），SSH 密钥登录 |
| CPU / 内存 / 磁盘 | 24 核 Intel Ultra 9 285K / 248 GB（可用 200 GB）/ `/` 剩 85 GB（98% 已用，未清理他人数据） |
| GPU | RTX PRO 6000 Blackwell，**102 GB 显存，空闲 100.7 GB**。`nvidia-smi` 因 NVML 驱动版本不匹配不可用，改用 torch 读取 |
| 依赖 | `/usr/bin/python3.12` + 隔离 `--target` 目录 `~/h1_thesis/pylibs`（385 MB）。**未建 venv**：两个系统 Python 的 `ensurepip` 均缺失、`python3-venv` 未安装，且不申请 sudo。torch 复用 Isaac 的 `2.11.0+cu128`（CUDA 可用），mujoco 3.3.7 / gymnasium 1.1.1 / SB3 2.9.2 |
| 该机异常 | load average ≈ 945，但 running 仅 1 线程、**899 个进程卡在 D 态**（含 `ps`/`pkill` 自身）。因此全程禁用 `ps/pgrep/pkill -f/nvidia-smi`，改用 `/proc/<pid>` 与日志判定进程 |
| 工作副本 | `~/h1_thesis/zerith_h1_mujoco/`（`rsync -az`，**未用 --delete**，未覆盖既有项目，本地原始工程未移动未删除） |
| 跨机一致性 | 场景 XML 的 SHA256 与本机**逐字节一致**；但动力学轨迹**不是逐位相同**（IK/BLAS 浮点路径差异）。故全部对比实验都在同一台机器完成 |

## 1. 部署 —— PASS

新增代码全部是新文件（不修改上游冻结资产）：

```
h1_assembly/spec.py           193 行  MDP 规格唯一真源
h1_assembly/env.py            601 行  6 维末端增量动作 + 伺服 + 穿透守卫
h1_assembly/perception.py     328 行  几何量 / 六维 wrench / 渲染视觉
h1_assembly/dr.py              96 行  域随机化 4 档预设
h1_assembly/curriculum.py      93 行  三阶段课程 + 升降级
scripts/env_factory.py         48 行
scripts/mdp_selftest.py       247 行  12 项验收 + 生成 MDP_SPEC.md
scripts/expert_baseline.py    188 行
scripts/train_rl.py           205 行  PPO / SAC + 课程逐阶段
scripts/eval_policy.py        124 行
scripts/aggregate_results.py   90 行
                       合计约 2 100 行
```

`config/m2_2_1/*.yaml`、`assets/scenes/*.xml`、`assets/objects/*.xml`、`assets/upstream/**` 全部原样未改。

## 2. 仿真环境 —— PASS

`scripts/mdp_selftest.py` 的 12 项检查在**本机与服务器都 12/12 通过**：

| 检查 | 实测 |
|---|---|
| 观测维度与声明一致 | obs=32（含视觉 36） |
| 观测有限且在量程内 | max abs = 3.456 |
| 动作空间 6 维 | (6,) |
| **动作对机器人真实施加** | 各轴 3 步工具位移 [x,y,z,rx,ry,rz] = [27.1, 12.0, 9.9, 14.2, 19.6, 7.0] mm |
| 奖励不可被"孔外下压"刷分 | 孔外下压 reward = −1.24，判 `depth_overshoot` 失败 |
| 成功与几何判据一致 | Expert 在 L0 成功，且成功态满足 depth/lateral/tilt/penetration |
| 穿透/力守卫终止 | 触发 `unsafe_force`，峰值穿透 5.02 mm |
| 最大步数截断 | `timeout` |
| 同 seed 复现初态 | 差值 **0.000e+00 m** |
| DR 取值范围 | 6 次采样 2.05–14.13 mm，上限 15 mm |
| 课程升降级逻辑 | promote=True / demote=True |
| 六维力/力矩接口 | \|wrench\| 0.00 → 102.12 |

几何量全部**实测而非读配置**：孔半径用 24 条射线从孔轴水平投射真实碰撞体测得（L0 = 10.0 mm）；孔口平面由墙箱体顶面推导；peg 半径从编译后的 geom 读取（因此零件公差随机化被正确反映）。

## 3. 六维力/力矩接口 —— PASS（附必要条件）

`AssemblyPerception.wrench_world()/wrench_tool()` 把接触求解器每个接触的力与力矩聚合到 peg，输出 tool 与 world 两个坐标系的 `[fx,fy,fz,mx,my,mz]`，力矩以 peg tip 为参考点。

**必须写清的限定**：上游 MJCF 是 `nsensor=0`，模型里**没有**力传感器元件。所以这不是"传感器读数"，而是**由真实接触力学计算的等效腕部 F/T**。它确实随接触变化（自检 0 → 102 N·m），并被成功判据、终止判据、奖励惩罚三处共用。若毕设要求"真实传感器元件"，这是一个需要补的差距（见 §12）。

## 4. MDP —— PASS（已冻结）

`docs/MDP_SPEC.md` 由自检脚本**从代码生成**，不是手写。要点：

- **动作（6 维末端增量）**：`Δx,Δy,Δz,Δroll,Δpitch,Δyaw`，归一化 [-1,1]，缩放 8 mm / 0.05 rad，经多种子可行解过滤的数值 IK 到 7 个关节位置伺服。**动作是相对"实测位姿"的增量**（不是指令累加器，累加会让指令跑飞）。
- **观测（32 维）**：关节位置 7、关节速度 7、peg tip 相对孔轴位置误差 3、peg 轴姿态误差 rotvec 3、**六维接触力/力矩 6**、peg 线速度 3、标量（lateral/tilt/depth）3。
- **成功（几何）**：depth ≥ 15 mm **且** ≤ 可用孔深+3 mm **且** 杆身在孔内（径向 ≤ 间隙+0.5 mm）**且** 倾角 ≤ 5° **且** 接触力 ≤ 30 N **且** 穿透 ≤ 0.5 mm。
- **终止**：success / timeout / unsafe_force(40 N) / peg_lost / tilt_collapse(35°) / nonfinite / depth_overshoot / penetration。
- **奖励**：势函数塑形（lateral、tilt、**封顶**depth、**垂直接近**）+ 成功 50 + 时间 −0.02 + 力二次惩罚 + 冲击惩罚 + 动作平滑 + 破坏性终止 −3。

## 5. Expert 基线 —— PASS

`scripts/expert_baseline.py`：搜索 → 粗对准 → 精插入，**与 RL 完全相同的 6 维动作接口与步数预算**，但可读取实测位姿（"特权基线"，已明示）。

| 单元格 | 成功 | 平均步数 | 峰值力 (N) |
|---|---|---|---|
| L0 chamfer | **4/4** | 10.0 | 0.00 |
| L0 flat | **4/4** | 10.0 | 0.00 |
| L1 chamfer | 3/4 | 10.2 | 84.81 |
| L1 flat | **4/4** | 10.0 | 0.00 |
| L2 chamfer | 1/4 | 18.0 | 33.87 |
| L2 flat | 1/4 | 40.0 | 64.49 |
| L3 chamfer | 3/4 | 43.5 | 42.40 |
| L3 flat | 3/4 | 17.5 | 76.95 |
| L4 chamfer | **4/4** | 18.2 | 30.47 |
| L4 flat | 3/4 | 25.2 | 81.65 |
| **合计** | **30/40 = 0.750** | — | — |

数据：`results/expert/expert_main_episodes.csv`、`expert_main_summary.json`。本地与服务器结果一致。

## 6. PPO —— PARTIAL（真实训练，但没学会）

用 SB3 的 PPO（未手写算法），Actor-Critic MLP [256,256]、连续 6 维动作、观测归一化、`SubprocVecEnv` 并行、checkpoint、TensorBoard、独立评估环境。

| run | 步数 | 用时 (s) | 最终评估 | 失败原因 |
|---|---|---|---|---|
| `smoke_ppo` | 20 480 | 100 | 0/5 | depth_overshoot ×5 |
| `ppo_curriculum_s0` | 307 200 | 1 327 | 0/10 | depth_overshoot ×10 |
| `ppo_strong_dr_s2` | 253 952 | 1 430 | 0/10 | depth_overshoot ×10 |
| `ppo_flat_L0_v5` | **251 904** | 626 | 0/10 | timeout ×10 |
| `ppo_curriculum_v3` | 202 752 | 1 017 | 0/10 | tilt_collapse ×10 |
| `ppo_curriculum_v7` | 153 600 | 485 | 0/10 | timeout ×10 |
| **合计** | **≈1.19 M** 步（PPO） | — | **0/55** | — |

吞吐：单 run 200–406 fps（8 环境）。checkpoint 与 SHA256 见各 `results/runs/<tag>/train_manifest.json`。

**训练曲线是真实的**（TensorBoard 在 `results/tb/<tag>/`）：例如 `ppo_flat_L0_v5` 的 `ep_rew_mean` 从 −20.7 升到 **−4.07**。但奖励上升**没有**转化为成功，这个过程暴露了三个真实的奖励设计缺陷（见 §10），修掉之后策略反而学会了"悬停"这一退化行为。

## 7. SAC —— PARTIAL（实现完成、训练完成、没学会）


`--algo sac` 与 PPO 共用**完全相同**的观测/动作/奖励/环境/测试集，只换算法（SB3 SAC，ent_coef=auto，buffer 300k，learning_starts 5k）。

| run | 步数 | 用时 (s) | 评估 |
|---|---|---|---|
| `sac_flat_L0_s0` | 150 000 | 675 | **0/10（全 timeout）** |

`ep_rew_mean` 在 −7.2 ~ −9.6 之间**无上升趋势**，即 150k 步内 SAC 未取得学习进展。**没有用 PPO 的结果冒充 SAC**：两组分别训练、分别评估、分别有 checkpoint（`model_sac_flat_L0_s0.zip`，sha256 `5e7878b8…`）。

## 8. 课程学习 —— PARTIAL（机制真实生效，但没有成功阶段）

`h1_assembly/curriculum.py` 三阶段：`search`（L0/L1，初始偏移 ≤15 mm）→ `coarse`（L2，≤6 mm）→ `fine`（L3/L4，≤2 mm）。**注意：这不是把五档孔径直接叫三个阶段**，每阶段把孔径范围与"使该行为成为必需"的初始偏差范围配对。

晋升门是**实测成功率**，不是步数：`success_rate ≥ 0.60`（窗口 20）升，`≤ 0.15` 降。

**它真实拦下过 3 次**（`ppo_curriculum_s0` / `v3` / `v7` 均在 stage 1 结束后 `0/10` → `promotion gate not met → stopping`），说明晋升门不是摆设。但没有出现成功阶段。

## 9. 域随机化 —— PASS

`h1_assembly/dr.py`：

| 预设 | 初始横向 | 初始倾角 | 偏航 | 零件公差 | 摩擦 | 起始高度 |
|---|---|---|---|---|---|---|
| none | 0 | 0 | 0 | 0 | — | 70 mm |
| weak | 0–3 mm | 0–0.5° | ±2° | ±0.1% | 0.30–0.60 | 60–80 mm |
| strong | 0–15 mm | 0–2° | ±5° | ±0.3% | 0.20–0.80 | 50–100 mm |
| held_out（**测试分布**） | 0–15 mm | 0–2° | ±5° | ±0.3% | 0.25–0.85 | 50–100 mm |

训练分布与测试分布是**两个对象**（`held_out` 的摩擦域与训练域不同），提供"关闭/弱/强"三档供消融。取值域已被自检验证（6 次采样 2.05–14.13 mm ≤ 15 mm 上限）。

## 10. 关键技术发现（论文的真正价值所在）

1. **该臂位置伺服有确定性的负载下垂**。给定同一关节目标，工具端静止时仍下沉数毫米；纯 IK 无法消除，而围绕该误差做反馈会**振荡**（实测 kp ≥ 0.3 就发散，因为伺服滞后与控制周期同量级）。解决办法是**前馈标定**（测量→累积偏置→再定位），做完后 reset 的 peg 横向偏差 **0.018 mm**、倾角 **0.0°**。这是本环境能达到的最精确定位。
2. **刚性抓取焊接允许手臂把 peg 硬压进夹具**，产生"横向为 0 的伪成功"（实测出现过 depth 25–37 mm 超过 20 mm 孔深却判成功）。加入**穿透守卫**后（`contact.dist < 0` 最大值 > 0.5 mm 即失败）这些全部变成 `penetration` 失败。**这是"不得修改判据让实验通过"的一次具体执行。**
3. **三个真实的奖励投机**，每一个都是先出现症状再定位：
   - **未封顶深度奖励**：300k 步 PPO 奖励 −8.9→−2.3 单调上升，但 10/10 评估 `depth_overshoot` —— 学会了"越压越深"。修法：深度势函数封顶 17 mm。
   - **未惩罚翻倒终止**：奖励升到 −0.92 但 10/10 `tilt_collapse` —— 学会了"快速翻倒"来逃避时间惩罚。修法：破坏性终止统一 −3。
   - **缺少垂直接近项**：修完上面两条后，策略奖励升到 −4.07 却 10/10 `timeout`，诊断显示 `a_z` 均值 **+0.57（在上升）**、depth 恒为 0.00 mm —— 势函数只奖励"居中+竖直"，最高收益行为就是**悬停**。修法：加入指向孔口的垂直接近项。
4. **任务难度随间隙非线性上升**：5 mm 间隙（L0）"直接下压"即可成功（0 N 接触）；1 mm 及以下必须对准，否则 60–85 N 触发终止。Expert 在 L2 反而最差（1/4），说明中档间隙与倒角/柔顺的配合存在"最差区"。
5. **L3/L4 接近几何极限**：`25 mm × tan(θ) ≤ 间隙`，L4 间隙 0.25 mm ⇒ 允许倾角仅 **0.57°**，而该臂接触前的自然倾角抖动约 1°。这与 Franka 上"M4.1 倾角 884 µm = 15.5× 间隙"同类，但**这是 H1 平台上的独立实测**。
6. **视觉通道精度有限**：实现了基于**相机渲染 RGB 图像**的亮度分割估计器（不使用任何仿真真值），实测横向估计平均误差 **4.72 mm**、最大 7.92 mm。因此 RL 主策略观测**不含视觉**（`obs_vision=False`），视觉作为可选接口与消融项保留。MuJoCo 的分割渲染在固定相机下会抛 `IndexError`，故改用 RGB。
7. **跨机不可逐位复现**：同一 seed、同一场景，本机与服务器的动力学轨迹不同（IK/BLAS 浮点路径），因此对比实验必须同机完成。这一点已写进 README。

## 11. 真实评估（全部逐 episode 可查）

被评策略 `ppo_flat_L0_v5`（251 904 步）。**所有单元格 0 成功**，且各档位数字完全相同（150 步、峰值力 0.00、最终横向 19.255 mm）——这是"策略从不接触工件、只在空中悬停"的指纹。

| 评估 | 范围 | 结果 |
|---|---|---|
| E1 PPO vs SAC | L0/L2/L4 × chamfer/flat | PPO **0/60**，SAC **0/10**（无区分度） |
| E2 课程 vs 无课程 | L0/L2/L4 | 两者均 0/10（课程 run 在 stage 1 被晋升门拦下） |
| E3 随机化强度 | none / weak / strong / held_out | 被评策略全部 0；测不出差异 |
| E4 已见 vs 未见 | L0,L2 vs L3,L4 | 均 0（策略对场景不敏感） |

数据：`results/eval/*_episodes.csv`（逐 episode：seed、步数、力峰值、力积分、最终位置/姿态误差、失败原因）、`results/eval/*_summary.json`、`results/summary/EVALUATION_SUMMARY.md`。

**当前实际成功率**：**Expert 0.750（30/40）；PPO 0.000（0/60）；SAC 0.000（0/10）。**

## 12. 还缺什么才能达到毕设验收 —— BLOCKED

### 12.1 唯一的核心缺口

**没有训练出能完成装配的策略。** 其余（环境、MDP、六维力接口、Expert、课程、域随机化、评估管线、可复现命令）都已经能跑、能复现、有数据。

### 12.2 阻塞原因（按证据强度）

1. **探索问题，不是环境问题**：Expert 在同一动作接口、同一步数预算下能到 0.750，说明动作空间/判据/环境可用；PPO 却在 250k 步后停在"悬停"。当前 shaping 让"不动"比"冒险接近"更安全。
2. **奖励仍然欠塑形**：三次投机说明"势函数—最优行为"的对齐还没做完。下一步最有希望的两条：把成功做成**分段子目标**（进入孔口 → 下压 5 mm → 15 mm，每段独立奖励），或在 stage 1 用 Expert 轨迹做**示范引导**（行为克隆预热 + PPO 微调）。
3. **训练预算不足**：单次 PPO 只有 20 万–30 万步。这类"接触丰富 + 6 维连续动作"任务的常规量级是数千万步；本次吞吐 200–400 fps 下，1 000 万步需 7–14 小时/run。
4. **子进程静默崩溃**：`SubprocVecEnv` 的 worker 在 v4/v7/v8 三次 run 中段崩溃（父进程只见 `EOFError`，子进程无 Python 异常，疑似 MuJoCo 段错误），每次都损失进度。稳健做法是改 `DummyVecEnv` 或加自动重启 worker 的包装。
5. **六维力传感器是"计算等效"而非元件读数**（上游 `nsensor=0`）。若答辩要求真实传感器接口，需要给 MJCF 加 `<sensor><force/>/<torque/>` 或在报告里明确采用等效 F/T。

### 12.3 明天可直接接着做的三件事（按性价比）

1. **示范预热**：用已验证的 Expert 生成 200–500 条成功轨迹，先 BC 预训练策略，再 PPO 微调 1M 步。这是把 Expert 的 0.750 迁移到 RL 的最短路径。
2. **子目标奖励**：把成功分解为可测的三段，避免"全有或全无"。
3. **SAC 加长 + 改 DummyVecEnv**：SAC 150k 远不足以判断（off-policy 需要 ≥1M）。

## 13. 文件与命令索引

### 13.1 代码（服务器 `~/h1_thesis/zerith_h1_mujoco/`，本地镜像 `h1_thesis_work/`）

`h1_assembly/{spec,env,perception,dr,curriculum}.py`、`scripts/{env_factory,mdp_selftest,expert_baseline,train_rl,eval_policy,aggregate_results}.py`、`README_H1_DRL.md`、`docs/MDP_SPEC.md`。

### 13.2 复现命令

```bash
cd ~/h1_thesis/zerith_h1_mujoco
export PYTHONPATH=~/h1_thesis/pylibs
PY=~/IsaacLab/env_isaaclab/bin/python

$PY scripts/mdp_selftest.py                              # 12/12
$PY scripts/expert_baseline.py --episodes 4 --levels L0,L1,L2,L3,L4 \
      --variants chamfer,flat --out results/expert --tag expert_main
$PY scripts/train_rl.py --algo ppo --level L0 --n-envs 8 --timesteps 400000 \
      --eval-episodes 10 --seed 11 --out ppo_flat_L0_v7
$PY scripts/train_rl.py --algo sac --level L0 --n-envs 4 --timesteps 300000 \
      --seed 0 --out sac_flat_L0_v0
$PY scripts/eval_policy.py --algo ppo \
      --model results/runs/ppo_flat_L0_v5/model_ppo_flat_L0_v5.zip \
      --levels L0,L2,L4 --variants chamfer,flat --dr held_out --episodes 20 --tag e1_ppo
$PY scripts/aggregate_results.py --root . --out results/summary
```

### 13.3 产物路径

| 内容 | 路径 |
|---|---|
| MDP 规格（生成） | `docs/MDP_SPEC.md` |
| 自检结果 | `results/selftest/mdp_selftest.json` |
| Expert 数据 | `results/expert/expert_main_episodes.csv` / `_summary.json` |
| 训练 run | `results/runs/<tag>/{config.json,train_manifest.json,model_<tag>.zip}` |
| 训练曲线 | `results/tb/<tag>/` |
| 评估数据 | `results/eval/*_episodes.csv` / `*_summary.json` |
| 评估汇总表 | `results/summary/EVALUATION_SUMMARY.md` / `evaluation_all.json` |
| 运行日志 | `~/h1_thesis/logs/*.log`（本地镜像 `logs_server/`） |

### 13.4 Checkpoint 与来源（防止"来源不明"）

| checkpoint | 步数 | SHA256（前 16） |
|---|---|---|
| `model_ppo_flat_L0_v5.zip` | 251 904 | `a2f74346193bb164` |
| `model_ppo_curriculum_s0.zip` | 307 200 | `799f174c151fa9e4` |
| `model_ppo_curriculum_v3.zip` | 202 752 | `c04c718b7b3cd849` |
| `model_ppo_curriculum_v7.zip` | 153 600 | `b121eeb78a0e7df8` |
| `model_ppo_strong_dr_s2.zip` | 253 952 | `d8878d34b9b3f03c` |
| `model_sac_flat_L0_s0.zip` | 150 000 | `5e7878b870782775` |
| `model_smoke_ppo.zip` | 20 480 | `13648e87b6bbe213` |

### 13.5 Git

本轮**未 push**、未创建远端分支。H1 工程本身**不是 git 仓库**（`zerith_h1_mujoco/` 无 `.git`），因此没有 commit 可供引用；所有改动以文件形式落在工作副本中，可用 `rsync` 与本地镜像比对。

## 14. 未完成任务清单

| 任务 | 状态 | 说明 |
|---|---|---|
| 训练出能成功装配的 PPO | **BLOCKED** | 0/60；需示范预热/子目标奖励 + 数千万步量级预算 |
| 训练出能成功装配的 SAC | **BLOCKED** | 0/10；150k 步远不足 |
| 三阶段课程全部打通 | **BLOCKED** | 机制已验证，但 stage 1 未通过，未进入 stage 2/3 |
| 有区分度的 E1–E4 对比 | **PARTIAL** | 管线跑通、数据齐全，但被评策略成功率 0，对比无解释力 |
| 训练侧 DR 消融（weak/strong 各一份策略） | **PARTIAL** | strong-DR 策略已训（253 952 步，0/10）；weak 未单独训 |
| 真实六维力传感器元件 | **PARTIAL** | 现为接触力学等效 F/T；上游 MJCF `nsensor=0` |
| 视觉通道接入策略 | **PARTIAL** | 接口已实现并测误差（4.72 mm），未进入主策略观测 |
| 视频/可视化产物 | **未做** | 时间不足 |
| 论文正文 | **未做** | 本报告只提供可写进论文的实测材料 |
