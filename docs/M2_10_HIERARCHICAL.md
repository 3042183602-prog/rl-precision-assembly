# M2.10 — 分层决策：让高层自己决定何时插入（最终结果）

目标：冻结 M2.7 搬运学生与 M2.9 插入学生，训练一个高层 PPO，在 `{carry, insert, retreat}` 三个选项上
**自己决定**何时结束对准、何时下压、卡住时是否后退重试，替换 M2.9 手写的交接条件 + latch。

## 验收结果

| 验收项 | 目标 | 实测 | 状态 |
| --- | --- | --- | --- |
| 抓取搬运 | 30/30 | 30/30（沿用冻结学生） | ✅ |
| 插入子技能 | ≥24/30 | **22/30**（全新种子 150300+，Wilson 0.55–0.85） | ❌ 差 2 例 |
| 完整任务 Pose-DR | ≥24/30 | **25/30**（全新种子 155300+，Wilson 0.66–0.93） | ✅ |
| 完整任务 nominal | — | **30/30 → 单一确定性轨迹成功，深度 19.8 mm** | 见 §4 说明 |
| 专家执行介入 | 0 | 0（专家只在 M2.8/M2.9 产过标签） | ✅ |
| 状态瞬移 / 物体写入 | 0 | 0 | ✅ |
| 连续成功视频 | 必须 | 3 条成功 + 1 条失败（保留） | ✅ |

## 1. 层次结构

`scripts/z210_hier_env.py`：

    carry   = 冻结的 M2.7 DAgger 学生（抓取/抬升/搬运）
    insert  = 冻结的插入学生（对中/下压/释放），M2.10 中在部署分布上重训
    retreat = 测量原语：夹爪闭合、上抬 35 mm 后保持（卡滞后退出孔口再试）

* 高层观测 51 维 = 43 环境状态 + 上一步选项 one-hot(3) + **销尖误差/倾角/是否夹住/插入深度**(4) + 选项内进度(1)；
  这 4 个量都是部署时可直接观测的，直接喂给决策层而不是让它从原始位姿里反推。
* 高层动作 `Discrete(3)`，每个选项最多 20 个低层控制步（0.8 s）；
* 奖励 = 选项边界上的势函数 `100·ΔΦ`（销尖误差、深度、倾角、脱手地板值 −0.03）+ 成功 +10 − 时间/脱手惩罚；
* **无瞬移、无物体写入**，成功判据仍是 M2.8 那一条。

`scripts/z210_train.py`（高层 PPO 128×128，6 并行环境）、`scripts/z210_warm.py`（决策级 BC 暖启动，
标签来自透明启发式：搬运→误差停滞→插入）、`scripts/z210_eval.py`（全新种子正式评估）。

## 2. 关键发现：决策层的上限由低层技能覆盖决定

三个决定性实验（全部实测）：

| 实验 | 结果 |
| --- | --- |
| A. 冻结的 M2.9 插入技能 vs 学生真实停顿状态 | 三个 checkpoint 全部 **0/20**、深度 0 |
| B. 专家从**同样**的停顿状态插入 | **3/4 成功，深度 19.8 mm** |
| C. 高层 PPO（有暖启动）在无可用插入选项时 | 3000+ 决策恒 **0/8**，退化成"只搬运" |

→ 物理可解、专家可解；缺的是**技能在部署分布上的覆盖**。决策层无法创造低层不具备的能力。

## 3. 修复：把插入技能训练在**部署分布**上

`z29_curriculum.py` 新增 `stall` 交接：**用冻结的搬运学生自己**跑到停顿（真实物理），交接状态实测为
销尖误差 5.5–9.8 mm、销尖高度 391.8–410.7 mm——与部署一致。

| 训练批次 | 状态数 | 插入技能（全新种子） |
| --- | --- | --- |
| stall（6 轮 ×20 幕） | 23 678 | 8/30 |
| stall3（14 轮 ×24 幕） | 47 712 | 20/30 |
| **stall4（16 轮 ×28 幕）** | 71 128 | **22/30**（深度 16.3 mm） |

## 4. 高层策略：结果与两处必须写清楚的方法学

| 训练 | 验证带 125000+（12 幕） | 全新测试带 | nominal |
| --- | --- | --- | --- |
| 旧技能 + hier（24k 决策） | 8/8 | 130300+ **23/30** | 30/30（深度 19.8 mm） |
| 同上 | — | 140300+ **17/30** | 30/30 |
| hier3（40k 决策，旧技能） | 12/12 | 145300+ **21/30** | 30/30 |
| **hier4（40k 决策，stall4 技能）** | 11/12 | **155300+ 25/30** | 30/30（深度 19.8 mm） |

**(1) 决策策略与它训练时的插入技能强耦合。** 把 hier3 的策略直接接到新技能上评估：**0/12**，
必须用新技能重新做暖启动 + 重新训练高层——不是简单地"换个更强的低层"就行。

**(2) 测试带之间存在明显波动。** 四个全新种子带依次是 23/30、17/30、21/30、25/30，
即真实水平约 **57%–83%**，不能只报最高的那次。上表的每一行都保留。

**关于 nominal 的 30/30：** `domain_randomisation=False` 时 episode 是**一条确定性轨迹**，重复 30 个种子
仍是同一条轨迹，因此它只证明"标称条件下成功、深度 19.8 mm"，**不是 30 次独立成功**。
M2.9"第一轮 nominal 成功 / 最终 checkpoint nominal 失败"的记录在 `docs/M2_9_INSERT_SKILL.md` 中原样保留。

## 5. 视频（连续 25 fps，从真实 reset 开始，专家零动作）

`results/z210/videos/`（模型 `results/z210/hier4/best` + 技能 `results/z210/insert_stall4/best_insert_skill.pt`）：

全部为**每个低层控制步渲染一帧**（control_dt 0.04 s）的连续 25 fps 视频，640×480，从真实 reset 开始：

| 文件 | 时长 | 结果 | 选项序列 |
| --- | --- | --- | --- |
| hier_nominal_success_seed156000.mp4 | 4.9 s（122 帧） | SUCCESS，深度 19.8 mm | carry×3 → insert×4 |
| hier_pose_dr_success_seed156300.mp4 | 5.2 s（129 帧） | SUCCESS，深度 19.8 mm | carry×4 → insert×3 |
| hier_pose_dr_success_seed156303.mp4 | 8.9 s（223 帧） | SUCCESS，深度 19.8 mm | carry×3 → insert×8 → retreat×2 |
| hier_pose_dr_success_seed156305.mp4 | 4.4 s（111 帧） | SUCCESS，深度 19.8 mm | carry×2 → insert×4 → retreat×1 |
| hier_pose_dr_failure_seed156315.mp4 | 24.0 s（600 帧） | FAILURE（保留，不剪） | carry×8 → insert×5 → retreat×34 |

失败视频（种子 156315）里高层**学会了退避**（34 次 retreat）但没能恢复，销被甩落（倾角 90°）——
这正是 §7 要解决的问题。

> 早期一版 z210_video.py 只在**每个选项**结束时渲染一帧，成功视频只有 6–8 帧（0.3 s）。已修正为
> 每个低层控制步渲染一帧并重新生成，旧文件已删除；此处记录该缺陷以免被误读。

## 6. 复现

    # 1) 插入技能（部署分布）：交接 = 冻结学生跑到停顿
    .venv/bin/python scripts/z29_insert_dagger.py --stage stall --mode subskill \
        --init results/z210/insert_stall3/best_insert_skill.pt --rounds 16 --episodes 28 \
        --epochs 60 --lr 4e-4 --test-seed 150000 --out results/z210/insert_stall4
    # 2) 高层：暖启动 + PPO（必须用同一个技能 checkpoint）
    Z210_INSERT_SKILL=results/z210/insert_stall4/best_insert_skill.pt \
        .venv/bin/python scripts/z210_warm.py --episodes 60 --out results/z210/hier_warm3.pt
    Z210_INSERT_SKILL=results/z210/insert_stall4/best_insert_skill.pt \
        .venv/bin/python scripts/z210_train.py --resume results/z210/hier_warm3 --steps 40000 \
        --n-envs 6 --eval-episodes 12 --test-seed 155000 --out results/z210/hier4
    # 3) 正式评估与视频
    Z210_INSERT_SKILL=results/z210/insert_stall4/best_insert_skill.pt \
        .venv/bin/python scripts/z210_eval.py results/z210/hier4/best results/z210/final_eval 155000
    Z210_INSERT_SKILL=results/z210/insert_stall4/best_insert_skill.pt \
        .venv/bin/python scripts/z210_video.py results/z210/hier4/best

## 7. 仍未达成与下一步

1. **插入子技能 22/30 < 24/30**：训练震荡（每轮 6/16–16/16 波动），需要更稳的选择口径
   （当前按 16 幕选点，噪声大）与更长聚合；这是唯一没达标的验收项。
2. **高层策略对低层技能版本敏感**（换技能后 0/12），说明它学到的是"贴着这个技能的时序"而不是
   与技能无关的切换准则；需要做技能参数随机化（训练时混用同一技能的多个 checkpoint）。
3. **失败象限是退避后的恢复**（34 次 retreat 仍失败）：retreat 目前只能上抬 35 mm，
   需要"上抬 + 重新对中"的复合恢复，或让高层在退避后重选 carry 重新搬运。
4. 四个测试带 57%–83% 的波动说明方差仍大；应把测试协议固定为多个 30 幕带的汇总（如 3×30）后再报单值。
