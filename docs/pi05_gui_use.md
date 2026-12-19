# Piper X GUI + π0.5 控制

## 安全行为

- 进入 GUI 后不会自动开启 π0.5；只有勾选“π0.5 策略控制”并再次确认后才发动作。
- 取消勾选会立刻作废旧请求并停止输出动作，但**不调用失能、复位或回零**，机械臂保持当前使能位置。
- 正常关闭 GUI 同样只停止发动作并断开通信；不会调用 `disable()`、`reset()` 或 `HOME_POSE`。
- 策略发送前会检查 6 轴全部使能、`arm_status=0`、两路相机和关节反馈是新鲜数据。
- 每个动作限制关节角、单步变化和夹爪开度；整臂异常、通信断开或反馈过期时自动停止策略输出。
- 软件不能防止断电、CAN 线松脱或急停后的机械特性变化；调试时仍应有物理支撑，急停按钮应在手边。

## 1. 更新服务器上的策略服务（旧服务需要重启一次）

本地终端：

```bash
cd /home/alaric/VLA_PIPER_X/2026-12-18_piperx_pi05_real_deploy
scp -P <SSH端口> src/serve_pi05.py root@<服务器IP>:/root/gpufree-data/
```

服务器终端：

```bash
cd /root/gpufree-data
export HF_HOME=/root/gpufree-data/hf_cache
export HF_LEROBOT_HOME=/root/gpufree-data/hf_cache/lerobot
export PYTHONUNBUFFERED=1
pkill -f "[s]erve_pi05.py" || true
nohup python serve_pi05.py \
  --checkpoint /root/gpufree-data/outputs/pi05_piper/checkpoints/003000/pretrained_model \
  --dataset-root /root/gpufree-data/datasets/piperx_pi05 \
  --port 8080 > /root/gpufree-data/outputs/serve_pi05.log 2>&1 &
sleep 5
tail -n 12 /root/gpufree-data/outputs/serve_pi05.log
```

看到 `policy server listening on 127.0.0.1:8080` 即正常。

## 2. 打开集成 GUI

本机已有 `config/server.env` 时，直接运行：

```bash
source ~/.bashrc
armpi
```

也可以手动设置变量后运行脚本：

```bash
cd /home/alaric/VLA_PIPER_X/2026-12-18_piperx_pi05_real_deploy
export PIPER_SERVER_IP=<服务器IP>
export PIPER_SERVER_PORT=<SSH端口>
bash scripts/deploy_pi05.sh
```

脚本会复用或建立 SSH 隧道，然后打开 GUI。以前只打开监控界面的 `armgui` 仍然可用，只是不会自动建立策略隧道。

新版采用动作块执行：当前设置为服务端预测 20 步、只执行前 5 步，客户端按 30 Hz 逐步下发；5 步全部下发后才发起下一次推理，属于严格串联模式。需要回退到预测/执行 50 步时：

```bash
# 服务器
python serve_pi05.py --prediction-steps 50 --execution-steps 50

# 本机
bash scripts/deploy_pi05.sh \
  --policy-rate 30 \
  --policy-execution-steps 50 \
  --policy-prefetch-steps 15
```

串联模式下每个 5 步动作块之后都会等待完整推理和网络往返；GUI 状态里的实际 Hz 会低于 30。若要恢复后台预取，可将本机参数设置为 `--policy-prefetch-steps 4`。

## 3. 在 GUI 中执行

1. 确认两路相机都有画面，关节使能正常，`arm_status=0`。
2. 把手放在急停附近，勾选右上角“π0.5 策略控制”并确认。
3. 暂停时直接取消勾选；机械臂应保持使能并停在当前位置。
4. 只有明确需要回预设位时才点“归零”，它会再次要求确认。
5. 关闭窗口时也会提示；正常退出不会失能或回零。
6. 每次执行会写入 `artifacts/policy_logs/policy_YYYYMMDD_HHMMSS.jsonl`，包含网络 RTT、原始动作、实际下发动作和关节反馈，用于分析抖动或执行频率问题。

如果勾选后显示“连接失败”，先检查服务器是否监听 `8080`、SSH 隧道是否建立、服务器日志是否已出现 `policy server listening`。

## 电子急停后恢复

`arm_status=1` 时，“清错”只会清关节故障，不能退出电子急停。新版 GUI 增加了独立的“恢复急停”按钮：

1. 先停止策略/遥操作，确认急停确实是有意触发。
2. 如果机械臂悬空，先用手托住或垫好支撑；确认运动范围内无人无障碍。
3. 点“恢复急停”并阅读确认框。程序退出电子急停、重新使能，并立即把保持目标设为恢复瞬间的实测角度。
4. 确认 GUI 显示“已恢复急停并保持当前位置”且 `arm_status=0`。

“恢复急停”不会用于自动限位恢复；限位或其它故障仍只停止动作，不会自动调用 `reset()`。
