# ZERITH-H1-PRO MuJoCo 部署说明

## 1. 环境与路径

| 项 | 值 |
|---|---|
| OS | Ubuntu 24.04.4 LTS |
| Kernel | 7.0.0-43-generic |
| Python | 3.12.3 |
| 项目实际路径 | `/srv/drone/Desktop/零次方/zerith_h1_mujoco` |
| 请求路径 | `~/Projects/zerith_h1_mujoco`（本会话 `/home` 只读，无法创建） |
| 上游仓库 | `assets/upstream/adapter-robot-zerith-h1-pro` |
| 上游 HEAD | `e5b2c3679499cb41ddaf3356f8810eeb9604237e` |

本会话的 `findmnt` 显示 `/home` 为 `ro`，因此没有在 `~/Projects` 下创建目录，也没有
通过修改系统挂载来绕过沙箱。所有脚本使用项目相对路径或 `config/robot_config.yaml`，
把项目整体移动到可写的 `~/Projects` 后可直接运行（建议重新创建 `.venv`，
不要复制绝对路径 shebang 的虚拟环境）。

## 2. 获取上游模型

```bash
cd .../zerith_h1_mujoco/assets/upstream
git clone https://github.com/PhyAgentOS/adapter-robot-zerith-h1-pro.git
cd adapter-robot-zerith-h1-pro
git rev-parse HEAD
git status --short
```

本次使用 GitHub HTTPS 完整 clone，未使用 ZIP 回退。clone 后仓库约 148 MB，
上游 `git status` 为空。

## 3. 资产完整性

检查脚本解析了 `scene.xml` 的 `<model file>` 和 `H1_PRO.xml` 的 35 个 `<mesh file>`：

- 36 个 XML 文件引用（1 个模型 + 35 个 STL）全部存在。
- `assets/mjcf/assets/` 下 35 个 STL 均存在。
- `assets/glb/H1_PRO.glb` 存在（约 1.6 MB）。
- URDF 有 70 个 `package://` 网格引用，未作为本项目的加载入口。
- 上游 MJCF 未修改；`assets/mjcf/H1_PRO.xml` 中没有缺失纹理或子模型引用。

报告：`logs/model_report.json`。

## 4. Python 环境

```bash
cd /srv/drone/Desktop/零次方/zerith_h1_mujoco
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

实际解析到的版本：

```text
mujoco 4.0.1
numpy 2.5.5
PyYAML 6.0.4
Pillow 13.0.0
glfw 2.11.0
PyOpenGL 3.1.10
mujoco-core 4.0.1
mujoco-studio 4.0.1
mujoco-studio-wasm 4.0.1
websockets 17.4
```

没有向系统 Python 安装包。`pip` 因 `/home/newyi/.cache/pip` 只读而禁用缓存，
不影响安装。

## 5. 场景入口与模型结构

入口：`assets/upstream/adapter-robot-zerith-h1-pro/assets/mjcf/scene.xml`。

`scene.xml` 提供地面、灯光、坐标标记、`global_overview` 相机，并通过：

```xml
<asset><model name="Zerith_H1_PRO" file="H1_PRO.xml"/></asset>
<attach model="Zerith_H1_PRO" body="robot_root" prefix="item_1/"/>
```

把机器人挂到 `item_1` 下，因此编译后所有机器人名称都有 `item_1/` 前缀。

实际加载结果：

```text
nbody=28  njnt=25  nq=25  nv=25  nu=25  nsensor=0  ncam=4  ngeom=40
timestep=0.002 s
gravity=(0, 0, -9.81)
mass=237.2324 kg
disableflags=0
```

## 6. 关节、执行器与末端

### 6.1 执行器分组

| 组 | 数量 | 类型 |
|---|---:|---|
| 升降 `daogui_joint` | 1 | position |
| 躯干 pitch/yaw | 2 | position |
| 左右 7 轴臂 | 14 | position |
| 左右夹爪（每侧 2 指） | 4 | position |
| 颈部 yaw/pitch | 2 | position |
| 左右中轮 | 2 | velocity |
| 合计 | 25 | 23 position + 2 velocity |

### 6.2 左右臂

每侧 7 个主关节：

| 左臂 | 右臂 | 范围（左 / 右，rad） |
|---|---|---|
| `left_shoulder_pitch_joint` | `right_shoulder_pitch_joint` | [-2.7925, 1.5708] / 同 |
| `left_shoulder_roll_joint` | `right_shoulder_roll_joint` | [-0.5236, 2.0944] / [-2.0944, 0.5236] |
| `left_shoulder_yaw_joint` | `right_shoulder_yaw_joint` | [-2.9671, 2.9671] / 同 |
| `left_elbow_joint` | `right_elbow_joint` | [-1.5184, 1.5708] / 同 |
| `left_wrist_roll_joint` | `right_wrist_roll_joint` | [-2.9671, 2.9671] / 同 |
| `left_wrist_yaw_joint` | `right_wrist_yaw_joint` | [-1.0472, 1.0472] / 同 |
| `left_wrist_pitch_joint` | `right_wrist_pitch_joint` | [-1.0472, 1.0472] / 同 |

夹爪关节是 slide：

- 左：`left_jaw_left_finger_joint` [-0.04, 0]，`left_jaw_right_finger_joint` [0, 0.04]
- 右：`right_jaw_left_finger_joint` [-0.04, 0]，`right_jaw_right_finger_joint` [0, 0.04]

所有 18 个臂/夹爪关节都能通过同名 position actuator 找到，25/25 个关节都有 actuator。
注意：这并不等于夹爪抓取接口已经标定；`control_arms.py` 不移动夹爪。

### 6.3 末端执行器

模型没有独立的 end-effector body：

- `left_end_effector_link` 是挂在 `item_1/left_wrist_pitch_link` 上的 geom/mesh；
- `right_end_effector_link` 同理。

因此末端 body 检查以 `*_wrist_pitch_link` 作为抓取工具坐标的父 body，夹爪手指 body 为：

- `item_1/left_jaw_left_finger_link`
- `item_1/left_jaw_right_finger_link`
- `item_1/right_jaw_left_finger_link`
- `item_1/right_jaw_right_finger_link`

## 7. 接触与“力觉”审计

### 7.1 硬件力觉接口

- MJCF：0 个 sensor，0 个 plugin，0 个 F/T sensor；这份 MJCF 内没有力觉通道。
- 仓库 `third_party/H1_SDK_1.3.7/.../lib/lib_h1_sdk_python.pyi` 存在真实硬件接口：
  `ForceSensorState`（Fx/Fy/Fz/Tx/Ty/Tz/Error_flag）与 `H1Robot.getForceSensorState()`；
  示例为 `third_party/.../example/h1_force_sensor.py`。
- 仿真脚本不导入 H1 SDK，也不调用该接口。上游 `config.yaml` 没有 force sensor 布尔开关；
  项目在 `config/robot_config.yaml` 中显式设置 `hardware.enable_h1_sdk: false` 和
  `hardware.enable_force_sensor: false`，并由 `zerith_common.assert_simulation_only` 强制检查。
- 仓库中的 `forcelimited/forcerange` 是 actuator 力限幅，不是力传感器。
- 本阶段没有修改上游硬件配置；硬件力觉接口在项目层被禁用，MuJoCo 原生接触仍保留。

### 7.2 原生接触

- `opt.disableflags=0`，`mjDSBL_CONTACT` 未设置。
- 35 个机器人 geom 的 `contype=0`，`conaffinity=1`；地面 `contype=1, conaffinity=1`。
  因为地面主动与机器人 `conaffinity` 匹配，所以初始仍有 8 个轮-地接触。
- 上游注释说明 `contype=0` 是为了避免 STL 自碰撞导致导轨卡住；本项目保留这一行为。
- 没有修改质量、惯量、摩擦、关节参数或 contact 参数。
- 未禁用碰撞检测或接触动力学。

### 7.3 上游物理缺陷

两个中间轮中心 `z≈0.0595 m`，半径约 `0.0835 m`，最低点约 `z=-0.0238 m`；
地面 `z=0`，且 `robot_root` 没有 free joint。结果是：

```text
ncon=8
max |normal contact force| ≈ 6.24e7 N
```

这是固定底座 + 轮子初始穿透造成的非物理约束力，不应作为真实轮地载荷使用。
为了遵守“不擅自修改上游模型”，没有通过删 geom、改摩擦、改质量或关闭接触来掩盖。
接触验证使用**仅内存中的验证场景**：根节点抬高 0.024 m，仅给左右腕/手指 geom 打开
`contype=2, conaffinity=1`，再落一个 50 g 球，读取接触状态、法向力和力矩。

验证结果：

```text
首次机器人接触: 0.090 s
首次地面接触:   0.698 s
最大机器人法向力: 1.666 N
最大接触力矩:     0.0783 N·m
探针最终状态有限: True
```

## 8. Viewer

```bash
python scripts/launch_viewer.py             # 交互式，鼠标旋转/平移/缩放
python scripts/launch_viewer.py --duration 5
python scripts/launch_viewer.py --headless --screenshot docs/screenshots/01_initial_pose.png
```

- 使用官方 `mujoco.viewer.launch_passive`，未禁用鼠标交互。
- 相机初始化为整机视角：lookat=(0,0,0.75)，distance=3.4，azimuth=135°，elevation=-18°。
- 实测 `viewer: STARTED`，3 s 自动关闭运行退出码 0；`control_arms --viewer` 也完成
  `status=ok`、`checks=PASS`，日志在 `logs/control_viewer_console.txt`。
- 当前主机为 Wayland + Xwayland，GLFW 使用 Wayland，启动时有 EGL/Zink 警告；
  第一次关闭 Viewer 曾出现一次 teardown 段错误（`logs/viewer_gui_console_teardown_segfault.txt`），
  后续两次干净运行 rc=0。该问题发生在退出清理而非模型加载/仿真。
- Wayland 窗口无法用 X11 `scrot` 抓取，故截图用官方 `mujoco.Renderer`，尺寸 1280×720。

## 9. 双臂控制与急停

```bash
python scripts/control_arms.py --arm both
python scripts/control_arms.py --arm left --viewer
python scripts/control_arms.py --arm right
python scripts/control_arms.py --arm both --estop-after 0.8
```

实现要点：

- 从模型读取实际 joint → actuator 映射，不假设接口。
- 目标 = settle 后测量位置 + 配置中的小偏移；同时受 joint range、actuator ctrlrange、
  `max_joint_delta_rad=0.20` 三重约束。
- 50 Hz 控制、10 个 0.002 s 物理子步，余弦 ease-in/ease-out。
- 非目标臂保持初始 ctrl；夹爪保持初始位置。
- 完成去程后按相同轨迹回到初始 ctrl，并在初始 ctrl 上保持 1.8 s。
- 急停：`SIGINT/SIGTERM` 或 `--estop-after`，立即把当前测量关节位置作为保持目标，
  停止轨迹，不继续回程；日志记录 `status=estop`。

实测：

| 场景 | 峰值主动变化 | 非目标臂峰值 | 回 home 误差 | 结果 |
|---|---:|---:|---:|---|
| both | 0.1650 rad | 0.0004 rad | 0.00116 rad | PASS |
| left | 0.1650 rad | 0.0006 rad | 0.00335 rad | PASS |
| right | 0.1650 rad | 0.0006 rad | 0.00105 rad | PASS |
| E-stop | 0.0720 rad | 0.0003 rad | 不适用 | PASS |

报告：`logs/control_both.json`、`logs/control_left.json`、`logs/control_right.json`、
`logs/control_estop.json`。

## 10. 复现完整验收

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

不要用删除缺失 mesh、关闭接触或降低模型完整性的方式让 Viewer “强行启动”。

## 11. 验收结论

见 `docs/ACCEPTANCE.md` 和 `logs/acceptance_summary.json`。核心结论：

- 模型加载、资源完整性、关节/actuator 映射：通过。
- Viewer 启动和整机显示：通过；截图和日志均已留存。
- 双臂运动、独立控制、返回、急停：通过。
- 接触引擎和接触力/力矩读取：通过；但上游轮-地初始穿透导致的接触力量级异常，
  作为已知上游模型问题保留，未用修改参数或关闭碰撞的方式掩盖。

## 12. M2.1 Peg-in-Hole 增量场景

M2.1 在现有机器人场景上增加装配台、Peg、Hole 和两个相机，参数统一由
`config/peg_in_hole.yaml` 管理。详细报告见 `docs/M2.1_SCENE_REPORT.md`。

```bash
source .venv/bin/activate
python scripts/build_peg_in_hole_scene.py
python scripts/launch_peg_in_hole.py
python scripts/launch_peg_in_hole.py --headless --screenshot docs/screenshots/peg_in_hole/global.png
python scripts/validate_scene.py
```

M2.1 验证结果：20/20 检查通过；同轴插入 20.007 mm，5 mm 偏差下与孔壁真实接触，
10 s 仿真稳定，机器人-地面接触为 0。

## 13. 未完成/不在本阶段

- 不开发 VLA、DRL、策略训练。
- 不接入真实 H1 SDK、相机流或硬件力觉。
- 不重建/替换上游模型，不修正上游轮高/底盘 free joint。
- 不对夹爪抓取、移动底盘导航或轮地摩擦标定做验收。
- M2.1 不做 IK、自动抓取/插入或机器人自主装配。
