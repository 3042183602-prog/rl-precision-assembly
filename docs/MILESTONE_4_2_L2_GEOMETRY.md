# MILESTONE 4.2：L2 几何课程晋升与正式评估

**任务**：从已通过正式评估的 L1 策略晋升到 L2（径向间隙 1000 µm），完成 40 Episode 官方评估。

## 结论先行

| 项 | 结果 |
|---|---|
| L2 是否真正完成训练 | **是**：61 440 步，`EXIT_CODE=0`，275 s 级用时，checkpoint 已存 |
| 40 Episode 官方评估 | **40/40 = 1.000**，Wilson 95% CI [0.9124, 1.0] |
| 相比 L1 | 成功率不变（均 1.000），平均步数 12.0 → 13.0，**开始出现接触**（0.00 N → 0.84 N） |
| 晋升门禁 | **PASS（对项目既有阈值 0.60）** + **EVALUATED**（无 L2 专用预注册门禁，见 §6）|
| 下一步 L3 | **不具备直接依据**：L2 数据推翻了 Stage 1 的倾角预算模型（见 §7），L3 需先重算门禁 |

---

## 1. Phase 0：实验前检查（逐项实测）

### 1.1 版本与工作区

| 检查 | 结果 |
|---|---|
| `adaptive_vla_assembly`（唯一 git 仓库）| HEAD `bc78729`，分支 `m4.1-factory-abc`；工作区**不干净**（M4.1 遗留的 5 处修改 + 未跟踪文件，与本轮 H1 工作无关，未触碰）|
| H1 工程 `~/h1_thesis/zerith_h1_mujoco/` | **不是 git 仓库**（`fatal: 不是 git 仓库`），因此无 HEAD 可报；所有变更以文件形式存在，靠 SHA256 追溯 |

### 1.2 Stage 1 修复是否仍在

| 项 | 结果 |
|---|---|
| `h1_assembly/env.py` | 持久化关节目标存在：`self._q_cmd`（214/365/533 行）、`MAX_Q_LAG_RAD` 抗饱和（531 行）|
| `h1_assembly/spec.py` | `MAX_Q_LAG_RAD = 0.15`（57 行）|

### 1.3 L1 正式 checkpoint 定位（本轮热启动权重）

| 项 | 值 |
|---|---|
| **L1 正式评估实际加载的 checkpoint** | `results/runs/m4_L1_seed101/model_m4_L1_seed101.zip`（取自 `results/eval/m4_L1_formal_summary.json` 的 `model` 字段）|
| SHA256 | `aff1779e542734f7220064641f5c25fc768e8c1865d3cf6246295f2a555cb5e3` |
| 训练记录 | `results/runs/m4_L1_seed101/train_manifest.json`：总 122 880 步（含自 L0 继承的 61 440），wall 277.2 s |
| 模型结构 | SB3 `MlpPolicy`，`net_arch [256,256]`；观测 32 维、动作 6 维（由 `h1_assembly/spec.py` 决定，L0→L2 未变）|
| 是否误用 L0 | **未误用**：另有 `ppo_L0_recovery_R5_v1/…` 与 `best_by_eval.zip`（sha `8d8649e3…`），均未用于本轮初始化 |

### 1.4 L2 几何资产

| 项 | 结果 |
|---|---|
| 场景 | `assets/scenes/m2_2_1_L2_chamfer.xml`，SHA256 `87c8eb4754f48f2b3214bbb64b31be4c6ecb60b6cc7e3877f901e928da069d0e` |
| 配置 | `config/m2_2_1/L2_chamfer.yaml`：`level: L2`、`bore_diameter 0.012 m`、`radial_clearance_mm: 1.0`、`chamfer_mm: 3.0` |

### 1.5 入口一致性

训练入口 `scripts/train_rl.py`、评估入口 `scripts/eval_policy.py` 与 L1 完全一致；本轮**冻结的超参数直接取自 `results/runs/m4_L1_seed101/config.json`**（未猜测）：

```
algo ppo · level L2 · variant chamfer · dr none · n_envs 3 · timesteps 61440
eval_episodes 12 · eval_every 20000 · eval_episodes_during 8 · max_steps 100
seed 101 · no_subproc true · reward_version R5
init checkpoint: model_m4_L1_seed101.zip (aff1779e…)
```

### 1.6 资源与残留进程

| 项 | 结果 |
|---|---|
| 本实验进程 | 训练前 **0 个**（逐 `/proc` 扫描 `train_rl|eval_policy|h1_thesis`）|
| GPU 显存 | `nvidia-smi` 因 NVML 驱动不匹配不可用（已知限制）；训练一律 `--no-subproc` 单进程 |

### 1.7 未归档 L2 数据 —— 与那条 0.58° 数据的来源核查

**核查结论：不存在任何 L2 训练或评估产物。** 目录扫描 `results/runs/*L2*`、`results/eval/*L2*` 为空（`e1_ppo_flat_L0L2L4_*` 是 M1 时期的旧归档，与本轮无关）。

Stage 1 报告中出现的 **"L2 首次接触倾角 0.58°"** 来源已确认，它**不是 L2 评估**：

```
文件: results/attitude_diagnosis/l4_attitude_verification.json
记录: { "level": "L2", "source": "policy", "tilt_at_contact_mean_deg": 0.575,
        "episode_max_deg": 5.3678, "meets_level_budget": false }
```

- 被测策略 = **冻结的 L0 策略**（不是 L2 训练策略），
- 规模 = **6 Episode 的诊断**，不是官方 40 Episode 协议，
- 该行自身 `meets_level_budget: false`。

⇒ **该数据属于"诊断数据"，既不是试运行也不是正式评估，不得视为 L2 已完成。** 本轮 L2 结论一律以 §3 的官方评估为准。

## 2. Phase 1：L2 PPO 训练

| 项 | 结果 |
|---|---|
| 初始化 | L1 正式 checkpoint `model_m4_L1_seed101.zip`（`aff1779e…`）|
| 几何 / 奖励 / DR | L2 / **R5（未改）** / 关闭 |
| 预算 | 61 440 步（实际总步数 184 320 = L1 继承 122 880 + 新增 61 440）|
| 用时 | 297.5 s |
| 退出码 | **EXIT_CODE=0**（无崩溃）|
| 训练中周期评估 | 122 883 → 8/8；142 884 → 8/8；162 885 → 8/8；182 886 → 8/8 |
| 阶段末评估（12 Episode）| **12/12** |

**控制器/IK/奖励/观测/动作/成功判据/几何定义全部未修改**（本轮唯一变化是 geometry L1→L2）。

### 2.1 最终 checkpoint

| 文件 | SHA256 |
|---|---|
| `model_m4_L2_seed101.zip` | `30028f5012c8f07413ce1cae7a83a434c2152268aac5e8afe48b2e261e5b7d03` |
| `stage0_L2_184320steps.zip` | `b429e33830e5dc11f4a1cf46ad7b296308e6c4a6e9c5684d9f4f7addcda942df` |
| `best_by_eval.zip` | `c575768ecd2e60e6c547ee5a88b58ab3771ed9e5a2433d73153a434fa9269c99` |

## 3. Phase 2：官方 40 Episode 评估

入口：`scripts/eval_policy.py`（官方 PPO Player，`deterministic=True`，未改推理）。同一入口本轮扩展了**环境统计层**的指标采集（奖励、首次接触倾角、episode 最大倾角、terminated/truncated），**未修改 Player、策略推理或成功判据**。

场景组成为 20 Episode × {chamfer, flat} = **40**，与 L1 正式评估一致。

| 指标 | 值 |
|---|---|
| 成功 / 失败 | **40 / 0** |
| 成功率 | **1.000** |
| Wilson 95% CI | **[0.9124, 1.0]** |
| 平均 Reward | **62.416** |
| 平均 / 最短 / 最长 Steps | **13.0 / 13 / 13** |
| **首次接触倾角**（均值 / 最大） | **3.163° / 3.362°** |
| **Episode 最大倾角**（均值 / 最大） | **5.081° / 5.107°** |
| 峰值接触力 | **0.842 N** |
| 接触力积分 | **0.0539 N·s** |
| Terminated / Truncated | **40 / 0** |

分组：`L2_chamfer` 20/20（13.0 步，峰值力 0.807 N）、`L2_flat` 20/20（13.0 步，峰值力 0.842 N）。

**首次接触倾角与 episode 最大倾角分开统计**：前者是 peg 首次触及工件时的姿态（决定能否入孔的几何量），后者包含卡滞后的压弯瞬态。两者相差 1.9°，正是必须分开的原因。

## 4. Phase 3：L1 / L2 对照

为保证同协议可比，**L1 用同一个扩展后的评估入口重测了一次**（原 L1 正式结果 `m4_L1_formal_summary.json` 保持原样未覆盖，新结果记为 `m4_1_L1_remeasured`）。

| 指标 | L1 | L2 |
|---|---|---|
| 几何间隙 | 3000 µm | **1000 µm** |
| 训练预算 | 61 440 步（含继承共 122 880）| 61 440 步（含继承共 184 320）|
| 正式成功 | 40/40 | **40/40** |
| 成功率 | 1.000 | **1.000** |
| Wilson 95% | [0.9124, 1.0] | [0.9124, 1.0] |
| 平均步数 | 12.0（12/12）| **13.0（13/13）** |
| 平均 Reward | 62.421 | 62.416 |
| **首次接触倾角** | **N/A（全程零接触）** | **3.163°**（最大 3.362°）|
| Episode 最大倾角 | 1.438° | **5.081°** |
| 峰值接触力 | **0.00 N** | **0.842 N** |
| 力积分 | 0.00 N·s | 0.0539 N·s |
| Terminated / Truncated | 40 / 0 | 40 / 0 |

### 4.1 逐条回答

**1. L2 是否继承 L1 的装配能力？** 是。同一热启动权重、同一预算，L2 达到 40/40。

**2. 几何精度提高后成功率发生了什么变化？** 成功率**没有变化**（1.000 → 1.000），但**接触行为发生了质变**：L1 全程零接触（力积分 0），L2 开始出现接触（0.84 N、力积分 0.054 N·s），步数 +1（12→13）。

**3. 首次接触倾角是否成为主要限制？** **否，至少在本轮不构成限制**：L2 首次接触倾角 3.163° **远高于** Stage 1 所用的直壁预算 2.2906°，却仍然 40/40 成功。这直接推翻了那个预算模型（见 §7）。

**4. 是否出现新的失败类型？** 无失败，因此没有新失败类型可报。**本轮没有样本能揭示 L2 的真实失效边界**——40/40 意味着 L2 对这一策略**尚未构成挑战**，这是一个对 L3 规划很重要的事实。

**5. 是否满足 L3 的前置条件？** **不能仅凭本轮数据判断**，理由见 §7：L3/L4 的门禁量（倾角）需要用修正后的模型重算，而 Stage 1 的直壁预算已被本轮数据证伪。

**6. 是否仅凭 Reward 上升就认定能力提升？** 没有。L2 的 Reward（62.416）与 L1（62.421）**几乎相同**，本轮也不据此声称能力提升；判断依据是成功率、接触行为与步数。

## 5. 一个必须纠正的结论（对本课题很重要）

Stage 1 报告用 `atan(间隙 / 25 mm)` 计算姿态预算，得到 L4 = 0.573°，并据此判定 L4 不达标。**该公式隐含"直壁孔、无倒角"的假设**，而所有 m2_2_1 级别实际都带 **3 mm × 45° 倒角**。

本轮数据直接证伪了直壁假设：

| | 直壁预算 | 实测首次接触倾角 | 结果 |
|---|---|---|---|
| L2（间隙 1000 µm）| 2.2906° | **3.163°**（超出 38%）| **仍 40/40 成功** |

若把倒角计入，孔口漏斗的外缘半径 = 孔径半径 + 倒角宽度，peg 尖端可容忍的横向偏差变为 `(孔半径 + 倒角宽) − peg 半径`：

| 级别 | 孔半径 | 倒角 | 漏斗容差 | 对应倾角 `atan(容差/25mm)` |
|---|---|---|---|---|
| L2 | 6.00 mm | 3 mm | 4.00 mm | **9.09°** |
| L4 | 5.25 mm | 3 mm | 3.25 mm | **7.40°** |

**这只是几何上界推导，不是实测结论。** 它的意义是：Stage 1 的"L4 预算 0.573°"把难度**高估了很多**，L4 可能并没有那么不可行；但 L3/L4 的真实门禁必须用实验确定，本轮按纪律**不启动 L3/L4**。

⇒ **这项修正不是为结果找理由，而是我自己上一轮结论的一个错误，必须记录并在下一轮据此重设门禁。**

## 6. Phase 4：晋升门禁判定

### 6.1 项目内既有的晋升门禁定义

`h1_assembly/curriculum.py` 中：

```python
promote_success_rate: float = 0.60     # 第 32 行
demote_success_rate: float = 0.15      # 第 33 行
```

该定义存在于 **M3 冻结快照** `results/frozen_milestone3/code_snapshot/h1_assembly__curriculum.py`（同样在第 32/74 行），因此是**预先存在、已冻结**的阈值，不是本轮自拟。

### 6.2 判定

| 标签 | 依据 |
|---|---|
| **PASS** | 对既有阈值 0.60：L2 实测 **1.000 ≥ 0.60**，且 40 Episode、Wilson 下界 0.9124 亦远高于 0.60 |
| **EVALUATED（必须同时声明）** | 该 0.60 是**行为课程（Stage）**的默认晋升阈值；项目**从未**为"几何 L0→L1→L2→L3→L4"单独预注册过成功率门禁。若评审要求的是几何专用门禁，则本轮只能给到 EVALUATED |

**不自行编造新阈值。** 若需要几何专用门禁，应在下一轮**先冻结**阈值再跑实验（否则就是事后调判据）。

## 7. 下一步（仅陈述，不执行）

1. **重算 L3/L4 的姿态门禁**：用倒角漏斗模型（§5）替代直壁公式，并**用实验标定**而不是纯几何推导。
2. **L2 尚未构成挑战**：40/40、零失败、力积分 0.054 N·s。若 L3 也要有判别力，可能需要先确认 L2 上是否存在"能失败"的参数区域（例如叠加倾角/摩擦）。
3. **保持既有冻结**：L0/L1 结果、Stage 1 修复、R5 奖励均未改动。

## 8. 交付物

| 内容 | 路径 |
|---|---|
| 本报告 | `docs/MILESTONE_4_2_L2_GEOMETRY.md` |
| 训练配置快照 / 日志 | `results/milestone_4_2_L2/train_config.json`；`~/h1_thesis/logs/m4_2_L2.log` |
| 最终 checkpoint | `results/runs/m4_L2_seed101/model_m4_L2_seed101.zip`（`30028f50…`）|
| `evaluation_40.json` | `results/milestone_4_2_L2/evaluation_40.json` |
| `evaluation_40.csv` | `results/milestone_4_2_L2/evaluation_40.csv` |
| `evaluation_summary.json` | `results/milestone_4_2_L2/evaluation_summary.json` |
| SHA256 清单 | `results/milestone_4_2_L2/SHA256SUMS.json` / `.md` |
| L1 重测（同协议对照）| `results/eval/m4_1_L1_remeasured_summary.json` |
| L1 原正式结果（未覆盖）| `results/eval/m4_L1_formal_summary.json` |

```bash
cd ~/h1_thesis/zerith_h1_mujoco
export PYTHONPATH=~/h1_thesis/pylibs
PY=~/IsaacLab/env_isaaclab/bin/python
# Phase 1
$PY scripts/train_rl.py --algo ppo --level L2 --variant chamfer --dr none \
  --reward-version R5 --no-subproc --n-envs 3 --max-steps 100 --timesteps 61440 \
  --eval-every 20000 --eval-episodes-during 8 --eval-episodes 12 --seed 101 \
  --out m4_L2_seed101 --resume results/runs/m4_L1_seed101/model_m4_L1_seed101.zip
# Phase 2
$PY scripts/eval_policy.py --algo ppo \
  --model results/runs/m4_L2_seed101/model_m4_L2_seed101.zip \
  --levels L2 --variants chamfer,flat --dr none --episodes 20 --tag m4_2_L2_official
# deliverables
$PY scripts/make_l2_deliverables.py
```
