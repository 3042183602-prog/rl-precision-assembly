# START HERE — ZERITH-H1-PRO MuJoCo 分享包

这是一个可独立解压运行的 ZERITH-H1-PRO MuJoCo 双臂仿真包。

## 1. 解压

```bash
tar -xzf zerith_h1_mujoco_share_2026-11-26.tar.gz
cd zerith_h1_mujoco
```

分享包不包含 `.venv`，请按下一步创建自己的 Python 环境。

## 2. 安装环境

要求：Linux x86_64、Python 3.12、能访问 PyPI、约 500 MB 磁盘空间。

```bash
chmod +x setup.sh verify_sim.sh
./setup.sh
```

脚本会在当前目录创建独立虚拟环境 `.venv`，安装：

- `mujoco==4.0.1`
- `numpy==2.5.5`
- `PyYAML==6.0.4`
- `Pillow==13.0.0`
- `glfw==2.11.0` / `PyOpenGL==3.1.10`

不会污染系统 Python。

## 3. 无窗口验收（推荐先跑）

```bash
./verify_sim.sh
```

它只做离屏/无窗口验证，不会弹窗：

1. 模型与资源检查
2. 左右关节/actuator 映射
3. 双臂运动与回位
4. 左臂单独运动
5. 右臂单独运动
6. 急停演练
7. 原生接触力/力矩探针
8. 离屏截图

最后应看到 `ALL HEADLESS CHECKS PASSED`。

## 4. 打开交互式 Viewer

```bash
source .venv/bin/activate
python scripts/launch_viewer.py
```

- 鼠标左键拖动：旋转
- 右键拖动：平移
- 滚轮：缩放

无显示器/SSH 环境不要直接运行 GUI，改用：

```bash
python scripts/launch_viewer.py --headless --screenshot logs/initial_pose.png
```

## 5. 双臂控制

```bash
source .venv/bin/activate
python scripts/control_arms.py --arm both          # 无窗口
python scripts/control_arms.py --arm left
python scripts/control_arms.py --arm right
python scripts/control_arms.py --arm both --viewer # 交互式观看（会弹窗）
python scripts/control_arms.py --arm both --estop-after 0.8
```

急停：运行中按 `Ctrl-C`，或使用 `--estop-after` 做脚本化演练。

## 6. 包里有什么

- `assets/upstream/adapter-robot-zerith-h1-pro/`：上游完整内容（**不含 .git**），
  包括 MJCF、35 个 STL、URDF、GLB、SDK、示例和测试。
- `scripts/`：模型检查、Viewer、关节检查、双臂控制、接触验证。
- `config/robot_config.yaml`：路径、关节列表、控制参数、相机、硬件关闭开关。
- `docs/`：部署说明、验收清单、实际截图。
- `logs/`：实际运行报告和日志。
- `requirements.txt` / `requirements.lock.txt`。

### 模型与已知限制

- 实际仿真入口：`assets/upstream/adapter-robot-zerith-h1-pro/assets/mjcf/scene.xml`
- 编译结果：28 body / 25 joint / 25 actuator / 0 sensor / 4 camera。
- 左/右臂各 7 个主关节 + 2 个夹爪关节；18/18 有 position actuator。
- **上游轮-地穿透**：两个中间轮最低点约 `z=-0.0238 m`，地面 `z=0`，且底盘固定；
  初始接触力读数约 `6.24e7 N`，量级不正常。未通过修改上游参数或关闭碰撞来掩盖。
- **底盘固定**：没有 free joint，不能用于移动底盘动力学/导航验证。
- **力觉**：MJCF 无 F/T sensor；vendored H1 SDK 有 `ForceSensorState` /
  `getForceSensorState()`，但本仿真不导入 SDK；项目配置
  `hardware.enable_h1_sdk=false`、`hardware.enable_force_sensor=false`。
- 截图由官方 `mujoco.Renderer` 离屏生成（Wayland 下 X11 截图工具抓不到 MuJoCo 窗口）。

## 7. 路径说明

分享包里的脚本文档保留了构建机器上的原始绝对路径
`/srv/drone/Desktop/零次方/zerith_h1_mujoco` 作为交付证据。
但**所有运行脚本都使用相对路径或 YAML 配置**，解压到任何目录都可以运行。
运行命令前只需要 `cd` 到解压后的 `zerith_h1_mujoco/`。

## 8. 校验

包内 `MANIFEST.sha256` 是每个文件的 SHA-256；解压后可执行：

```bash
sha256sum -c MANIFEST.sha256
```

外层压缩包的校验值在 `zerith_h1_mujoco_share_2026-11-26.tar.gz.sha256`。
