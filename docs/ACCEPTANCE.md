# 验收清单

验收以实际运行结果为准，证据保存在 `logs/`，截图保存在 `docs/screenshots/`。
状态说明：**PASS** = 已验证；**PARTIAL** = 功能存在但上游模型有明确物理缺陷。

## 1. 逐项验收

| # | 验收项 | 状态 | 证据 |
|---:|---|---|---|
| 1 | 仓库成功下载 | PASS | 完整 Git clone；HEAD `e5b2c3679499cb41ddaf3356f8810eeb9604237e`；上游 `git status` 干净 |
| 2 | 模型资源完整 | PASS | 36 个 MJCF 文件引用（1 模型 + 35 STL）全部存在；0 missing；`logs/model_report.json` |
| 3 | MJCF 成功加载 | PASS | `nbody=28, njnt=25, nq=25, nv=25, nu=25, nsensor=0, ncam=4` |
| 4 | MuJoCo Viewer 成功启动 | PASS | `logs/viewer_gui_console_1.txt`：`interactive viewer: STARTED`，3 s 后 rc=0；`logs/control_viewer_console.txt`：Viewer+双臂控制 rc=0 |
| 5 | 机器人完整显示 | PASS | 1280×720 离屏截图；初始位姿机器人亮色像素包围盒约 x=561..775、y=212..569，未触边；`01_initial_pose.png` |
| 6 | 左右臂关节识别正确 | PASS | 每侧 7 主关节 + 2 夹爪；`logs/joint_report.json` |
| 7 | Actuator 与关节映射正确 | PASS | 25/25 joint 有同名 actuator；18/18 臂/夹爪关节为 position；轮子 2 个 velocity |
| 8 | 双臂完成小幅度运动 | PASS | 峰值 0.1650 rad；`logs/control_both.json`；截图 `02_arms_moved.png` |
| 9 | 返回初始位置 | PASS | 双臂最大误差 0.00116 rad；左 0.00335；右 0.00105 |
| 10 | 仿真接触计算正常 | PARTIAL | 接触引擎启用、接触状态和力可读；但上游固定底座+轮地穿透导致初始接触力约 `6.24e7 N`，量级不正常。探针验证力 1.666 N、力矩 0.0783 N·m |
| 11 | 没有关闭碰撞和接触动力学 | PASS | `disableflags=0`、`mjDSBL_CONTACT=False`；未改 contact/friction/mass/inertia/joint 参数；上游文件未修改 |
| 12 | 硬件力觉配置处理 | PASS | MJCF 中 0 sensor/plugin；vendored SDK 存在 `ForceSensorState`/`getForceSensorState`，但仿真不导入 SDK；项目层 `enable_h1_sdk=false`、`enable_force_sensor=false` 并由 loader 强制 |
| 13 | 左右臂可独立控制 | PASS | left-only 时右臂峰值 0.0006 rad；right-only 时左臂峰值 0.0006 rad |
| 14 | 急停机制 | PASS | `--estop-after 0.8` 在 0.82 s 触发，保持当前位置；`logs/control_estop.json` |

## 2. 关键运行命令

```bash
cd /srv/drone/Desktop/零次方/zerith_h1_mujoco
source .venv/bin/activate

python scripts/inspect_model.py
python scripts/inspect_joints.py
python scripts/launch_viewer.py --headless --screenshot docs/screenshots/01_initial_pose.png
python scripts/control_arms.py --arm both --screenshot docs/screenshots/02_arms_moved.png
python scripts/control_arms.py --arm left
python scripts/control_arms.py --arm right
python scripts/control_arms.py --arm both --estop-after 0.8
python scripts/verify_contacts.py
```

Viewer 真实 GUI 启动（会打开窗口）：

```bash
python scripts/launch_viewer.py --duration 5
python scripts/control_arms.py --arm both --viewer
```

## 3. 关键结论

### 模型是否成功加载？

是。MjModel 从 `scene.xml` 成功编译；25 个关节、25 个执行器、4 个相机、0 个传感器。

### 左右臂是否能够独立控制？

是。18 个臂/夹爪关节都有同名 position actuator；单侧运行时另一侧峰值变化约 0.0006 rad。

### 仿真接触物理是否正常？

**部分正常**：

- 正常部分：MuJoCo 原生碰撞与接触约束启用；`ncon`、`mj_contactForce`、接触位置、
  接触力矩 `r × f` 均可读取；探针场景在 0.090 s 产生机器人接触，最大法向力 1.666 N。
- 异常部分：上游 `robot_root` 固定、两个轮子穿透地面约 2.38 cm，导致上游场景
  初始 8 个接触的约束力量级约 `6.24e7 N`。这不是可用的轮地物理，已在文档中明确记录，
  未通过删 geom/改摩擦/关闭接触来掩盖。

### 哪些硬件力觉配置已关闭？

**MJCF 内没有力觉通道；厂商 SDK 的硬件力觉接口在项目层被禁用。**

- MJCF：0 个 `<sensor>`、0 个 `<plugin>`、0 个 F/T 通道。
- vendored H1 SDK：存在 `ForceSensorState` / `H1Robot.getForceSensorState()`，示例
  `third_party/.../example/h1_force_sensor.py`。
- 本项目 `hardware.enable_h1_sdk=false`、`hardware.enable_force_sensor=false`；
  所有仿真脚本不导入 H1 SDK，且 `assert_simulation_only` 会拒绝误开启。
- 上游没有对应的布尔开关，因此没有修改上游硬件配置；MuJoCo 原生接触计算、
  碰撞检测和接触动力学全部保留。

### 当前还有哪些问题？

1. 上游轮-地穿透与固定底座导致非物理接触力；需要上游修正几何/底座自由度。
2. 移动底盘没有 free joint，不能用于底盘动力学或导航验证。
3. 无真实力觉传感器；接触力仅为 MuJoCo 原生接触读数。
4. URDF 使用 `package://`，未作为独立加载路径；MJCF 才是已验证入口。
5. 末端执行器没有独立 body，end-effector mesh 挂在 wrist_pitch body 上。
6. Wayland/Mesa 下 Viewer 启动有 EGL/Zink 警告；首次 teardown 出现过一次段错误，
   后续运行 rc=0；截图采用离屏 Renderer。
7. 项目未能放在字面 `~/Projects`，因为当前 `/home` 只读；实际路径见 README。

## 4. 范围

本阶段只完成 MuJoCo 仿真基础设施；没有开发 VLA、DRL、模型训练、真实硬件驱动或相机流。
