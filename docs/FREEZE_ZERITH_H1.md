# ZERITH-H1 MuJoCo 工程冻结说明

冻结原因：真实机器人仿真装配成功率持续为 0，继续在关节限位/执行器饱和/碰撞建模/传统控制器上调参已偏离核心目标（VLA + 世界模型 + DRL 的学习型自适应装配）。本文件只做冻结与资产盘点，不删除、不覆盖任何既有文件。

## 冻结范围
- M2.2.4 装配场景修复、传统控制器开发、腕关节饱和/限位调参、MuJoCo 场景重构。
- 基于少量失败轨迹的世界模型训练（暂停，代码与检查点保留）。

## 已完成、可复用成果
| 模块 | 文件 | 状态 |
|---|---|---|
| 数值 IK（7-DOF 阻尼最小二乘） | scripts/m2_2_kinematics.py | 实测 1e-4 m / 3e-3 rad |
| 力矩反馈 + 全 DOF 重力补偿 | scripts/m2_2_1_control.py | 装配区末端误差 0.118-0.42 mm |
| 六维接触力观测（工具系） | scripts/m2_2_2_contact.py | 静置实测 0.3041 N = mg |
| 笛卡尔导纳控制器 | scripts/m2_2_2_admittance.py | 实现完成，未取得装配成功 |
| 几何/深度量测 | scripts/m2_2_4_measure.py | 尖端世界坐标、轴向深度、夹角、穿透量 |
| 独立 Peg-Hole 物理诊断 | scripts/m2_2_4_diag.py | 自由工件同轴进入 10 mm、力 0.304 N |
| 分级难度场景 | config/m2_2_1/L*.yaml | 10 套独立配置 |
| 世界模型（JEPA 风格） | world_model/*.py | 可训练可评估，验证损失劣于 persistence |
| Gymnasium 环境 | scripts/m2_2_env.py | check_env 通过 |

## 未解决问题
1. L0 0/20、L1 0/20；下降指令曾被 IK 接受门控拦截，修复后工件在孔口倾斜卡死（weld 刚性握持 + 腕关节 kp=40 N*m/rad、±9 N*m）。
2. 装配区腕关节余量仅 0.005-0.008 rad。
3. 世界模型数据不足，动作条件优势未体现。
4. M2.1 场景/报告/20-20 回归完好。

## 迁移可复用
六维接触力观测与量测定义、世界模型数据 schema（observation/action/privileged_state/label）、末端相对位姿增量动作表示。
