# M2.4 — Z1 抓取/搬运强化学习环境（MDP 规格）

本文件是 `scripts/z1_env.py` + `scripts/z1_reward.py` 的**规格书**：状态/动作/奖励/终止的
逐项定义、全部缩放常数、观测向量逐维索引、课程阶段，以及**已知限制**。文中每个数值都是代码里的
常量名，可直接与源码对照。

| 交付物 | 路径 |
|---|---|
| 环境类 `Z1PickPlaceEnv` | `scripts/z1_env.py` |
| 奖励（版本化，默认 R1） | `scripts/z1_reward.py` |
| 单元检查（23 项） | `tests/test_z1_env.py`、`tests/run_checks.py` |
| 冒烟运行结果 | `results/z1_env_smoke.json` |

运行方式：

```bash
cd /srv/drone/Desktop/零次方/zerith_h1_mujoco
.venv/bin/python -m pytest tests -q          # 23 passed
.venv/bin/python tests/run_checks.py         # 无 pytest 时的等价运行器
.venv/bin/python scripts/z1_env.py --smoke --episodes 50   # 50 随机回合 + 4 段脚本专家
```

---

## 1. 场景与坐标系

环境复用**既有**场景 `assets/scenes/z1_grasp_demo.xml`（由 `scripts/z1_grasp_scene.py`
生成）：地面 + 固定基座人形机器人 + 基座(pedestal) + 一个 free-joint 圆柱。

* **没有**等值约束（`model.neq == 0`），**没有** mocap（`model.nmocap == 0`），没有外部力：
  物体只能被夹爪的接触/摩擦带走。构造时断言，违反即抛异常。
* 物体与基座的尺寸、静置高度、夹爪开口**全部在构造时从编译后的 model 读取**（几何量、mesh 顶点），
  不写死在环境里，因为场景生成脚本仍在迭代中（本次开发期间物体从 150 mm 改成了 260 mm，
  环境无需改一行代码）。
* 环境**在内存里**（`mujoco.MjSpec`）追加一块**静态目标台** `goal_pad`（50 × 50 mm，台面高度与
  pedestal 相同），供阶段 3/4 的"运到目标/放到目标"使用。**不落盘**，不修改别人的场景文件；
  `add_goal_pad=False` 可关闭（此时目标退化为一个悬空坐标，阶段 4 无法落地）。
  `mjSpec.worldbody.add_site("goal_site")` 仅作可视化标记，无物理。

| 量 | 当前值（从 model 测得） |
|---|---|
| 圆柱半径 / 高度 / 质量 | 11.0 mm / 260 mm / 0.150 kg |
| 圆柱静置中心高度 `obj_rest_z` | 0.1855 m（= pedestal 顶 0.055 + 半高 0.13 + 0.5 mm） |
| 圆柱公称 xy | (0.470, −0.175) |
| pedestal 顶面 `pedestal_top_z` | 0.055 m |
| 夹爪全开开口 `jaw_opening0` | 76.29 mm（由指尖 mesh 顶点测得） |
| 指面沿工具 x 的范围 | −18.5 … +63.6 mm（pad 中心 +22.5 mm） |
| 指面 z 半高 `pad_half_z` | 30.5 mm |
| 目标台 xy / 台面高 / 物体静置高 | (0.400, −0.285) / 0.055 m / 0.185 m |

**坐标与帧**

* 世界系 z 向上，重力 −9.81 m/s²，物理步长 0.002 s（`implicitfast`）。
* TCP（工具中心点）= 腕部 body 原点 + `R @ [0.134, 0, 0]`，与 `m2_2_kinematics.TOOL_OFFSET`
  及 `scripts/z1_ik.py::StateIK.tcp()` 完全一致。
* 侧抓姿态 `R_SIDE = I`：工具 x = 世界 +x（接近方向），工具 y = 世界 +y（夹爪开合方向）。

---

## 2. 状态（观测向量，固定 42 维，float32）

原始 SI 单位，不做归一化（观测里既有 m 也有 rad/N，训练脚本可自行归一化）。
**顺序即 `OBS_LABELS`**，下面是逐维索引表：

| 索引 | 名称 | 单位 | 含义 |
|---|---|---|---|
| 0–6 | `q_right_0..6` | rad | 右臂 7 个关节位置，顺序见 `RIGHT_ARM_JOINTS`（shoulder pitch/roll/yaw、elbow、wrist roll/yaw/pitch） |
| 7–13 | `dq_right_0..6` | rad/s | 对应关节速度 |
| 14–16 | `tcp_x,y,z` | m | 实测 TCP 位置（世界系） |
| 17–19 | `tcp_rotvec_*` | rad | 工具姿态误差 `rotvec(R_SIDE @ R_tcp^T)`，世界系 |
| 20–22 | `obj_x,y,z` | m | 物体质心（= 自由关节 qpos[0:3]） |
| 23–25 | `obj_rotvec_*` | rad | 物体姿态旋转向量（由自由关节四元数得到，相对单位姿态） |
| 26–28 | `obj_vx,vy,vz` | m/s | 物体线速度（自由关节 qvel[0:3]，世界系） |
| 29–31 | `goal_x,y,z` | m | 目标点（阶段 3/4 为配重台中心 + 物体静置高；阶段 1/2 为物体初始位置，见 §6） |
| 32–34 | `contact_fx,y,z` | N | 作用在物体上的**合力**（各接触点 `mj_contactForce` 求和，见 §7 符号约定）；限幅 ±1000 N 保证有限 |
| 35 | `pad_force_left` | N | 左指与物体接触力模长之和 |
| 36 | `pad_force_right` | N | 右指与物体接触力模长之和 |
| 37 | `finger_q_left` | rad | 左指关节（∈[−0.040, 0]） |
| 38 | `finger_q_right` | rad | 右指关节（∈[0, 0.040]） |
| 39 | `lateral_offset` | m | TCP 接近轴到物体轴线的**垂直距离**：`‖(o−p) − ((o−p)·x̂)x̂‖`，x̂ 为工具接近轴。抓取位姿处为 0 |
| 40 | `object_height_above_rest` | m | 物体质心相对静置高度的抬升量 `obj_z − obj_rest_z` |
| 41 | `in_gripper` | 0/1 | 物体中心是否落在"钳口盒"内（见 §7） |

观测保证有限（`_observe()` 内断言），长度错或出现 NaN/Inf 会抛 `RuntimeError`。
框架：`gymnasium.spaces.Box(-inf, +inf, (42,), float32)`。

---

## 3. 动作（7 维，float32，先裁剪到 [−1, 1]）

| 索引 | 含义 | 缩放常数 | 单位/上限 |
|---|---|---|---|
| 0–2 | TCP 位置增量（TCP/世界系同向） | `POS_STEP_M = 0.010` | 每单位 10 mm |
| 3–5 | 工具姿态增量（旋转向量，世界系左乘：`R_cmd ← expm(dr) @ R_cmd`） | `ROT_STEP_RAD = 0.05` | 每单位 0.05 rad |
| 6 | 夹爪命令：+1 全开，−1 全闭 | `FINGER_MAX_RAD = 0.040` | 见下 |

**夹爪映射（精确、可测）**

```
u        = (1 − a[6]) / 2          # 闭合比例 u ∈ [0, 1]：a[6]=+1 → u=0（全开）；a[6]=−1 → u=1（全闭）
q_left   = −0.040 · u              # 左指关节目标，范围 [−0.040, 0]
q_right  = +0.040 · u              # 右指关节目标，范围 [0, +0.040]
```

> 任务草稿里写的是 `u = (a[6] − 1)/2`，那是上式的相反数：它会给出 `q_left = +0.040`，
> 落在左指关节范围 [−0.040, 0] **之外**。这里按符号正确的形式实现，并用
> `test_gripper_action_mapping` 逐点断言 `q_left = −0.040u`、`q_right = +0.040u`。

指关节目标按 `FINGER_RATE_RAD = 0.008 rad/控制步`（0.2 rad/s）限速，避免闭合瞬间的冲量把物体弹飞。

**动作如何被"执行"（不瞬移）**

1. 位置增量先加到**TCP 命令** `_tcp_cmd`（这是唯一的控制器状态，reset 时清空）。
2. **导前限幅**（`CMD_LEAD_MAX_M = 0.020`）：命令最多领先**实测** TCP 20 mm
   （`cmd = p_meas + clip(cmd − p_meas, ±0.020)`）。这是原 demo
   `z23_side_grasp.py::servo_to(lead_mm=15)` 的同一手法，**不是装饰**：位置伺服在重力下有约
   12 mm 静差，命令不领先就无法把手臂往上抬；而不限幅则会让 25 Hz 闭环振起来
   （实测：去掉限幅后 TCP 摆幅 ±30 mm）。
3. 命令再夹到工作区盒：`_tcp_cmd ∈ [obj_xy0 −(0.30, 0.26) … +(0.22, 0.26)]`，且 z ≥ `CMD_MIN_Z=0.02`。
4. 用 `StateIK`（状态自洽阻尼最小二乘 IK，40 次迭代，位置 0.2 mm / 姿态 2 mrad 容差）
   解出 7 个关节目标，写入**位置执行器** `data.ctrl`（关节范围裁剪）。
5. `SUBSTEPS = 20` 个物理步（共 `CONTROL_DT = 0.04 s`，25 Hz）用 `mj_step` 积分。

**手臂只按关节目标跟踪，绝不瞬移**：`step()` 从不写 `qpos`；`StateIK.solve` 会临时写入并
**恢复**现场（见 `z1_ik.py`）。`test_arm_is_driven_by_position_targets_not_teleports` 检查零动作
时 `ctrl` 不变、关节位移极小。reset 时把手臂放到"停车位"是一次性的初始条件设置
（`PARK_BACK_M=0.14`、`PARK_UP_M=0.12`，IK 种子固定为 `qpos0`）。

---

## 4. 奖励（版本 R1，`z1_reward.py`）

$$r_t = \Phi_{ap}(t)-\Phi_{ap}(t{-}1) + \Phi_{al}(t)-\Phi_{al}(t{-}1) + r_{grasp}
 + \Phi_{lift}(t)-\Phi_{lift}(t{-}1) + \Phi_{tr}(t)-\Phi_{tr}(t{-}1) + r_{place}
 + r_{bonus} - p_{force} - p_{act} - p_{pen}$$

| 项 | 公式（常量见 `R1Params`） | 范围/步 | 说明 |
|---|---|---|---|
| `approach` | `Φ_ap = −1.0 · min(d_tcp→grasp / 0.20, 1)`，奖励取差分 | ±1.0 | TCP 到**冻结的**抓取位姿的距离，势函数形式 |
| `alignment` | `Φ_al = −0.5 · (min(lateral/0.05,1) + 0.5·min(rot/1.571,1))`，取差分 | ±0.75 | TCP 相对物体接近轴的横向偏差 + 工具姿态误差 |
| `grasp` | `0.05 · n_pads_in_contact`（0/1/2） | 0…0.1 | 每指接触 0.05，双指 0.1 |
| `grasp_bonus` | 首次进入 carry_gate 时 +5 | 一次性 | |
| `lift` | `Φ_lift = 2.0 · clip(lift/0.10, 0, 1)`，取差分，**乘 carry_gate** | ±2.0 | 高度塑造 |
| `lift_bonus` | 首次 `lift ≥ 0.05` 且 carry_gate 时 +15 | 一次性 | |
| `transport` | `Φ_tr = 3.0 · clip(1 − d_goal/d_goal0, 0, 1)`，取差分，**乘 carry_gate**；仅阶段 ≥3 | ±3.0 | 目标接近进度 |
| `place` | `2.0 · carry_gate`，当阶段 4 且 `goal_ok`（已释放且静置于目标） | 0…2.0/步 | |
| `contact_force_penalty` | `−min(0.02·clip(F−5, 0, 25), 0.5)` | 0…−0.5 | 力上限封顶 |
| `action_penalty` | `−0.05 · mean(a²)` | 0…−0.05 | |
| `penetration_penalty` | `pen > 0.004 m` 时 −2.0 | 0 / −2.0 | |
| `success_bonus` | 成功终止时 +40 | 一次性 | |

**为什么全部用"势函数差分"而不是"绝对距离惩罚"**：绝对形式下停在原地每步都在扣分，于是
"早点失败（回合结束、扣分停止）"反而优于"老老实实做完整动作"。**这是实测出来的**：改成势函数
之前，随机策略回合约 −783，而"随机乱撞把物体打翻、100 步内失败"的回合只有 −96——奖励在鼓励破坏。
势函数版本里，静止 ≈ 0、成功 ≈ +60…+90，方向就正了（Ng et al. 1999 的结论：势函数塑造不改变最优策略）。

**"不接触就不给奖励"的显式闸门 `carry_gate`**（`z1_reward.py::carry_gate`）——lift / transport /
place / grasp_bonus / lift_bonus 全部乘它：

```
carry_gate = 1  ⟺  in_gripper（物体中心在钳口盒内）
                ∧ both_pads_contact（左右指接触力 > CONTACT_EPS_N = 0.05 N）
                ∧ penetration ≤ 0.004 m（见 §7）
```

于是"用指尖把物体推着走"、"从外侧用闭合的钳口拖着物体走"、"隔空让物体动"都恰好得到 **0**，
而穿插/挤压只会让接触力惩罚变大。`test_reward_no_moving_the_object_without_contact` 用合成
特征逐项断言这些项为 0（并通过 `reward_v1` 的纯函数性注入"抬起 100 mm、无接触"的作弊状态）。

**防"刷分"（no farming）**：唯一的常驻正项是 0.05/指接触；整段 400 步超时最多 40，
低于成功终局奖励（grasp 5 + lift 15 + success 40 = 60），因此"抓住不放直到超时"永远劣于完成任务。
`test_reward_is_bounded_and_monotone_in_lift` 与 `test_approach_reward_is_progress_based_not_time_based`
断言势函数项在"保持不动"时为 0。

---

## 5. 终止与成功

**通用失败（任何阶段，`terminated=True`, `info["failure"]` 给出原因）**

| 条件 | 常量 | `failure` 字符串 |
|---|---|---|
| 物体所受合力 > 40 N | `FORCE_FAIL_N` | `excessive_contact_force` |
| 物体中心低于静置高度 45 mm（被打翻/掉下台） | `FALL_MARGIN_M` | `object_knocked_off_pedestal` |
| 物体中心水平离开起点 0.60 m | `OBJECT_ESCAPE_M` | `object_escaped_workspace` |
| 超过该阶段步数预算 | `STAGE_MAX_STEPS` | —（`truncated=True`） |

**成功（`terminated=True`, `info["success"]=True`）按阶段**，条件是**实测状态**（绝不看标志位），
且必须**连续保持 `HOLD_STEPS = 8` 步**（0.32 s，滤掉瞬时抖动）：

| 阶段 | 成功谓词 |
|---|---|
| 1 reach_grasp | `in_gripper ∧ both_pads_contact` 连续 8 步 |
| 2 grasp_lift | 阶段 1 + `obj_z − obj_rest_z ≥ LIFT_MIN_M = 0.050` |
| 3 lift_transport | 阶段 2 + `‖obj_xy − goal_xy‖ ≤ GOAL_TOL_XY_M = 0.030` |
| 4 pick_and_place | 阶段 2（抓持条件在释放后不再要求）+ 已释放 `opening ≥ D_obj + 0.010` + 静置于目标：`‖obj_xy−goal_xy‖ ≤ 0.030`、`|obj_z − goal_rest_z| ≤ GOAL_TOL_Z_M = 0.015`、`‖v_obj‖ ≤ REST_SPEED_MPS = 0.030` |

**步数预算（宽松）**：`STAGE_MAX_STEPS = {1: 300, 2: 400, 3: 500, 4: 600}`（12/16/20/24 s 仿真时间）。
脚本专家实际用 69/71/87/152 步完成，余量 2–4 倍。

**成功完全依赖物体高度与接触，不依赖任何"脚本成功"标志**：环境对脚本侧抓的成败完全无感——
成功判定只看 `obj_z`、接触力和目标距离，没有任何 flag/weld。开发期间 `z23_side_grasp.py`
先失败后成功（见 §9.1），环境在这两种情况下都不需要改。

---

## 6. 课程（curriculum）

`stage ∈ {1,2,3,4}`，可**在构造时**给、**在 reset 时**给、**运行中**改：

```python
env = Z1PickPlaceEnv(stage=2)                       # 构造
obs, info = env.reset(seed=0, options={"stage": 3}) # 每回合切换
env.set_stage(4)                                     # 下一次 reset 生效
```

| 阶段 | 名称 | 目标（`STAGE_GOALS`） | 步数预算 | 目标点 `obs[29:32]` |
|---|---|---|---|---|
| 1 | `reach_grasp` | 双指夹住物体并保持 | 300 | 物体初始位置（无运输语义） |
| 2 | `grasp_lift` | 阶段 1 + 抬起 ≥ 50 mm | 400 | 同上 |
| 3 | `lift_transport` | 阶段 2 + 物体 xy 到目标 30 mm 内 | 500 | 目标台中心 + 静置高 |
| 4 | `pick_and_place` | 阶段 3 + 释放后静置于目标 | 600 | 同上 |

阶段 1/2 把目标点设成物体初始位置，于是"到目标距离"特征恒为 0（`transport` 项也只在阶段 ≥3 生效），
不会给低阶段引入无意义的运输信号。随机化（`domain_randomisation=True`，默认开）只扰动
**物体初始位姿**：xy ±8 mm（`RAND_OBJ_XY_M`）、偏航 ±0.4 rad（`RAND_OBJ_YAW_RAD`）；
静置高度不扰动（否则会与 pedestal 初始穿插）。

---

## 7. 确定性、无作弊不变量（全部有单元测试）

1. **reset(seed) 可复现**：同一 seed 两次 reset 得到**逐位相同**的观测
   （`test_reset_determinism_same_seed`，用 `tobytes()` 比较）；不同 seed 在随机化开启时给出
   不同物体位姿（`test_domain_randomisation_changes_object_pose`）；随机化关闭时与 seed 无关。
   为保证逐位一致，reset 里会清零 `qfrc_applied`、`qacc_warmstart`（接触求解器热启动）、`ctrl`、
   `qvel`、`time`，并把停车位 IK 的种子固定为 `qpos0`。
2. **不写物体 qpos**：唯一的写入口是 `_set_object_pose()`，只在 `reset()` 调用；`step()` 里
   有运行期断言（计数变化即抛异常）。`test_object_qpos_is_never_written_during_step` 断言 40 步
   随机动作后计数不变；`test_object_does_not_move_when_the_policy_does_nothing` 断言零动作 60 步后
   物体水平位移 < 1 mm、竖直 < 2 mm（全部来自物理沉降）。
3. **无等值约束 / 无 mocap**：构造时断言 `neq == 0`、`nmocap == 0`；`model.na == 0`
   （执行器无内部状态，不会跨回合残留）。
4. **回合间无控制器状态泄漏**：reset 清空 TCP 命令、朝向命令、指关节命令、上一帧势函数量、
   `_grasp_hold`/`_success_hold`、以及 6 个一次性奖励标志
   （`*_bonus_paid` / `*_bonus_counted`）。`test_no_controller_state_leaks_across_resets` 在做过
   25 步随机动作后再 `reset(seed)`，要求观测与全新 reset 逐位相同；
   `test_repeated_identical_episode_gives_identical_return` 要求连续两个相同回合**回报完全相等**
   （这条测试是为了抓一个真实 bug：`*_counted` 标志没在 reset 里清，导致第二个回合起
   一次性奖励再也不发）。
5. **手臂不瞬移**：见 §3 第 5 点。

---

## 8. 实测结果（本次运行）

来源：`results/z1_env_smoke.json`（50 个随机动作回合 + 4 个脚本专家回合 + 1 个静止回合，
stage 4，seed 0…49）。该 JSON 同时记录当次运行的场景哈希
（`scene_file.sha256 = 83c97577…9412`）与全部几何量，便于与场景文件对账——场景由另一位
agent 维护，开发期间物体高度从 150 mm 改到 260 mm，本环境未改一行代码即跟随（几何全部从 model 读）。

| 策略 | 回报（均值 ± 标准差） | 成功 | 说明 |
|---|---|---|---|
| 随机动作（50 回合） | **−8.65 ± 3.10**（min −10.58，max −0.68） | **0 %** | 37 次超时、13 次把物体打翻；平均 509 步；物体最大抬升 −0.5 mm |
| 静止不动（零动作，600 步） | **+0.02** | 否 | 势函数奖励让"什么都不做"≈ 0 |
| 脚本专家 stage 1 | **+47.22**（69 步） | **是** | 双指夹住即成功 |
| 脚本专家 stage 2 | **+63.41**（71 步） | **是** | 物体抬升 71.2 mm |
| 脚本专家 stage 3 | **+67.66**（87 步） | **是** | 物体距目标 10.9 mm（保持抓持） |
| 脚本专家 stage 4 | **+86.09**（152 步） | **是** | 释放并静置于目标 6.8 mm 内 |

脚本专家在 4 个 seed × 4 个阶段上 **16/16 全部成功**（每段 69–152 步，预算 300–600 步）。
随机策略与静止策略都在 0 附近，成功策略 +47…+86：**奖励把"做对"与"什么都没做/乱做"分开了**，
且随机回合里"早早把物体打翻"不再比"慢慢尝试"得分高（势函数改造之前是 −96 vs −783，方向相反）。

---

## 9. 已知限制（如实记录）

1. **脚本侧抓（`scripts/z23_side_grasp.py`，另一位 agent 负责）的状态变化**：
   * 开发早期（物体 150 mm 的旧场景）它是**失败**的：`results/z1_side_grasp/side_grasp_report.json`
     记录物体在 adjust 阶段被扫出 pedestal（`z≈0.011 m`、`lift_mm = 0`、`success = false`）。
     本环境因此在设计上**完全不依赖"脚本成功"标志**：成功只由 `obj_z`/接触/目标距离判定。
   * 本文件最后一次核对（`--out-dir results/z1_env_sidegrasp_check`，未覆盖对方的产物）时它
     **已经成功**：`SUCCESS: True`，两指接触 2.81/2.84 N，抬升 51.75 mm，保持 3 s 漂移 0.31 mm，
     全部 13 项检查 PASS。
   * 结论：环境的正确性不依赖它，但两者现在**互相印证**——脚本用 `StateIK` + 导前限幅 +
     `R_SIDE`，本环境用的是同一套伺服公式（见 §3）。
2. **手臂 + 躯干是欠阻尼系统，闭环增益必须小**：位置执行器在重力下静差约 12 mm，25 Hz 闭环在
   gain ≈ 1 时会振荡（实测 TCP 摆幅 ±30 mm）。实测扫描（lead 20 mm）：
   gain 0.08 → 192 步成功；gain 0.12 → 121 步（最好）；gain 0.20 → 121–160 步；
   lead ≤ 8 mm 时手臂**抬不动**（命令被夹在静差之下）。因此环境把导前限幅固定为 20 mm，
   脚本专家用 gain 0.12。**训练出来的策略也必须自己学会低增益**——这是真实的被控对象特性，
   环境没有替它做（环境只做导前限幅，不做增益限制）。
3. **物体在钳口内会缓慢下滑**（约 0.3 mm/步）：实测抬到 57 mm 后，TCP 保持不动 50 步，
   物体相对钳口下滑约 20 mm。因此脚本专家要抬到 100 mm 才算"物体离地 70 mm"。
   这是接触/摩擦参数（`friction 1.0`、`solref 0.004 1.0`）的真实结果，不是环境 bug。
4. **手指全闭时两指几何会重叠约 3.8 mm**（空钳口）：厂商指行程 ±40 mm、全开 76.2 mm，
   所以空载全闭开口为 −3.8 mm。真实抓取时物体把两指挡住，实测开口 ≈ 物体直径。
   穿度量 `penetration = max(0, D_obj − opening)` 在抓住时约 2 mm，小于 4 mm 阈值，
   因此不触发惩罚；阈值本身是常量 `R1Params.penetration_eps_m`。
5. **目标台是环境在内存里加的静态几何**（`goal_pad`，50×50 mm），不在共享场景文件里。
   若场景的 pedestal 高度/位置改变，目标台会自动跟随（同高、相对物体公称 xy 偏移
   `GOAL_OFFSET_XY = (−0.070, −0.110)`）。若目标台与 pedestal 空间冲突（物体公称 xy 大幅改变时
   可能发生），需要调 `GOAL_OFFSET_XY`。
6. **随机动作回合不会成功**（0/50），也没有探索噪声/课程调度器：这是环境，不是训练脚本。
   `stable-baselines3` 未安装，环境只按 gymnasium API 写（`reset -> (obs, info)`、
   `step -> (obs, reward, terminated, truncated, info)`），可直接接 SB3/RLlib。
7. **观测未归一化**，量纲混杂（m / rad / N）；阶段 1/2 的目标点是物体初始位置（占位语义）。
8. **单回合 ~1 ms/步**（20 物理步 + 40 次 IK 迭代），600 步约 0.6 s；50 回合 smoke 约 35 s。
   未做并行环境封装（`gymnasium.vector` 可直接套用，但未验证）。

---

## 10. 常量总表

```
动作/控制      POS_STEP_M=0.010 m   ROT_STEP_RAD=0.05 rad   FINGER_MAX_RAD=0.040 rad
               FINGER_RATE_RAD=0.008 rad/step   CONTROL_DT=0.04 s   SUBSTEPS=20
               IK_MAX_ITER=40   IK_TOL_P=2e-4 m   IK_TOL_ROT=2e-3 rad
               CMD_LEAD_MAX_M=0.020 m
               工作区盒: [obj0 −(0.30,0.26) … +(0.22,0.26)]，z ≥ 0.02 m
任务阈值       LIFT_MIN_M=0.050   HOLD_STEPS=8   GOAL_TOL_XY_M=0.030   GOAL_TOL_Z_M=0.015
               REST_SPEED_MPS=0.030   RELEASE_OPENING_M=0.010
失败阈值       FORCE_FAIL_N=40   FALL_MARGIN_M=0.045   OBJECT_ESCAPE_M=0.60
步数预算       {1:300, 2:400, 3:500, 4:600}
回合/随机化    PARK_BACK_M=0.140   PARK_UP_M=0.120   RAND_OBJ_XY_M=0.008
               RAND_OBJ_YAW_RAD=0.40
钳口判据       IN_GRIPPER_DY_FRAC=0.8   IN_GRIPPER_DZ_M=0.100   IN_GRIPPER_DX_MARGIN=0.010
               CONTACT_EPS_N=0.05
目标台         GOAL_OFFSET_XY=(−0.070, −0.110)   GOAL_PAD_HALF_XY=0.025
奖励 R1        w_approach=1.0 (scale 0.20)   w_align=0.5 (lat 0.05, rot π/2, rot_w 0.5)
               w_grasp_per_pad=0.05   grasp_bonus=5   w_lift=2.0 (scale 0.10)   lift_bonus=15
               w_transport=3.0   w_place=2.0   success_bonus=40
               w_contact_force=0.02 (soft 5 N, cap 25 N, penalty cap 0.5)
               w_action=0.05   penetration_eps_m=0.004   penetration_penalty=2.0
```
