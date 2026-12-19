# Piper X + π0.5 真机部署调试

调试日期：2026-12-18～2026-12-19

本项目整理 Piper X 从臂、SO-101 主臂、双相机遥操作与采集、LeRobot 数据导出、π0.5 微调及真机闭环控制的代码和调试产物。

## 硬件与软件

- 从臂：AgileX Piper X，6 关节 + AGX 夹爪，固件 `S-V1.9-1`
- 主臂：SO-101 leader，6 个 STS3215 舵机，串口 `/dev/ttyACM0`
- 相机：两路 Dabai DC1，通常为 `/dev/video2` 与 `/dev/video4`
- CAN：`can0`，gs_usb，1 Mbps
- 本机：Ubuntu，Python 虚拟环境 `/home/alaric/venv`
- 训练：LeRobot 0.4.1 + π0.5，L40S 46 GB，3000 steps

## 目录

```text
src/            控制、采集、转换、训练服务与导出源码
scripts/        GUI、策略隧道和 LeRobot 启动脚本
config/         标定文件、CAN/udev 规则、桌面入口、私有服务器配置
docs/           使用说明、工作日志和组会汇报
analysis/       MATLAB 训练曲线脚本
artifacts/      轨迹 CSV/NPZ/图、训练图、策略日志和便携压缩包
data/           30 条原始采集数据与归档（约 711 MB，不上传 Git）
archive/        重复解压副本、旧缓存与迁移脚本（不上传 Git）
```

## 快速启动

重新加载一次 shell 配置，让新别名生效：

```bash
source ~/.bashrc
```

只打开监控/采集 GUI：

```bash
armgui
```

自动建立 π0.5 SSH 隧道并打开集成 GUI：

```bash
armpi
```

也可以不依赖别名直接运行：

```bash
cd /home/alaric/VLA_PIPER_X/2026-12-18_piperx_pi05_real_deploy
/home/alaric/venv/bin/python src/arm_gui.py
```

策略默认关闭，只有确认现场安全后在 GUI 中勾选“π0.5 策略控制”才会向机械臂发动作。取消勾选、关闭 GUI 或正常断开不会失能、复位或自动回零；电子急停后使用独立的“恢复急停”按钮，并先做好物理支撑。

### π0.5 动作块与 30 Hz 执行

- 当前调试配置为：服务端一次预测 **20 步**，只返回前 **5 步**重新规划。
- 客户端按本地时钟在 **30 Hz** 执行，缓冲区剩余 4 步时后台预取下一块。
- checkpoint 原本按 `chunk_size=50` 微调；`20/5` 是当前真机消抖实验，可随时回退。
- 服务端启动参数控制预测/执行 horizon，客户端参数控制执行步数与预取阈值。

当前 20/5 参数已经作为默认值。需要回退到一次取回更多已预测动作时，可在两端分别调整：

```bash
# 服务器端
python serve_pi05.py \
  --prediction-steps 50 \
  --execution-steps 50

# 本机端
bash scripts/deploy_pi05.sh \
  --policy-rate 30 \
  --policy-execution-steps 50 \
  --policy-prefetch-steps 15
```

执行 5 步只有约 0.17 秒窗口，约 0.13 秒后就会请求下一块；若“模型推理 + 网络 RTT”超过该窗口，动作缓冲区会短暂耗尽。因此 20/5 是否能稳定在 30 Hz，需要看实际日志里的 `effective_rate_hz` 和 `rtt_ms`。

## 数据与导出

- 原始数据：`data/datasets/pi05_raw/pick_the_orange_lock_and_place_it_in_the_box/`
- 30 episodes，23,610 帧，约 13.1 分钟，含关节/夹爪 state、action 和两路 640×480 视频
- 原始归档与校验文件：`data/archives/`
- 数据清单：`data/manifests/`
- π0.5 真机轨迹：`artifacts/policy_exports/`
- 组会报告：`docs/组会汇报_数据采集_2026-12-18.md`

重新导出最新一次策略日志：

```bash
/home/alaric/venv/bin/python src/export_policy_log.py
```

## 单独测试 SO-101 → Piper X 映射

所需文件：

- `src/so101_to_piper.py`：实时映射主程序
- `src/piper_mapping.py`：关节对应关系和方向
- `src/feetech_bus.py`：SO-101 舵机总线读取
- `src/piper_x_check.py`：Piper CAN 连接与状态辅助
- `src/project_paths.py`：统一路径
- `src/so101_calibrate.py`：主臂标定
- `config/so101_calib.json`：当前这套主臂的标定值

当前实测映射：

```text
ID1 shoulder_pan  -> J1  sign -1
ID2 shoulder_lift -> J2  sign +1
ID3 elbow_flex    -> J3  sign +1
ID4 wrist_flex    -> J4  sign +1
ID5 wrist_roll    -> J6  sign -1
ID6 gripper       -> 夹爪
J5                 无主臂对应，保持当前值
```

同门第一次使用：

```bash
# 激活同门自己的 Python 虚拟环境后，确认主臂舵机在线
python src/feetech_bus.py \
  --port /dev/ttyACM0 --scan

# 使用自己的 SO-101 时先重新标定，不要直接套用别人的标定值
python src/so101_calibrate.py \
  --port /dev/ttyACM0

# 只观察映射输出，不驱动 Piper
python src/so101_to_piper.py \
  --port /dev/ttyACM0 --dry-run
```

确认方向和角度百分比合理、Piper 周围安全且急停在手边后，去掉 `--dry-run` 再运行。Ctrl+C 默认保持当前位置并保持使能；只有显式加入 `--home-on-exit` 才会回预设位。

## 本机私有配置

`config/server.env` 保存当前 GPU 服务器地址和 SSH 端口，已加入 `.gitignore`，不会上传 GitHub。公开模板只使用 `PIPER_SERVER_IP`、`PIPER_SERVER_PORT` 和 `PIPER_SERVER_USER` 环境变量。

## Git 与 GitHub

仓库只提交源码、配置模板、文档和小型向量图/PNG；不提交采集数据、视频、ZIP、NPZ、策略运行日志和 `config/server.env`。

本地仓库已经初始化为 `main`，文件也已暂存，但尚未创建提交。完成 GitHub 账号身份配置并创建空仓库后，在本目录执行：

```bash
git config user.name "<GitHub 用户名或显示名>"
git config user.email "<GitHub 绑定邮箱>"
git commit -m "Initial commit: Piper X pi05 real deployment"
git remote add origin <你的 GitHub 仓库地址>
git push -u origin main
```

如需把大体积数据集也做云端备份，应使用 GitHub Release 附件、对象存储或网盘，而不是直接塞入 Git 历史。
