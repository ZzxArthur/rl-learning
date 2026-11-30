# Piper Reach 真机终端

程序持续接收 `can0`，在终端输入以基座为参考的 XYZ（厘米），由 SAC+HER Actor 运行到达策略。实时窗口并排显示全局与腕部 RGB。策略使用关节和末端反馈，相机画面供操作员查看。

## 启动与交互

在仓库根目录用 `piper` 环境启动。

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B \
  twice_step/piper_reach/sim2real/control.py
```

- 输入 `35 -15 30` 设置目标，输入下一组坐标可更换目标。目标回显使用厘米，日志中的 `target_m` 使用米。
- 输入 `h` 或 `home` 按六轴关节角返回起始姿态，末端约 `(-0.8, 14.1, 18.4)` cm。各轴误差连续 10 步均不超过 0.5° 时报告到位。[离开起始位置前的反馈](runs/control_20261125_140455_555578.jsonl)
- 输入 `status` 查看六轴实测角度、驱动器使能和 CAN 反馈状态。
- 启动时会自动请求 CAN / MOVE J。示教结束后，程序先等机械臂停稳，再请求待机，收到确认后切换 CAN。输入 `can-mode` 可重新请求，输入 `status` 查看回报。
- 输入 `stop` 停止当前目标，输入 `quit` 结束程序。相机窗口用 `q` 关闭，终端输入 `views` 可以重开。
- `--global-camera` 和 `--wrist-camera` 支持更换视频设备。默认全局为 `CC1WC52010P`，腕部为 `CC15C52034Z`，通过设备序列号定位。

控制周期 40 ms。接受目标后，按最新关节状态运行 Actor，每步关节目标增量上限默认 1°，MOVE J 速度参数默认 15%。连续 10 步的末端误差小于 1 cm 后报告到位。速度、步幅与超时分别由 `--speed`、`--step-deg`、`--timeout` 设置。终端事件和已经发出的关节目标记入 `runs/control_*.jsonl`。

## 2026-11-25 实机核对

两路 DaBai DC1 相机实拍确认并同时出图。初次桌面运行遇到相机采集超时，改为两路独立采集、断流自动重连后，窗口与两路图像均已打开。`can0` 波特率 1 Mbps，3 秒被动抓取 9,718 帧。固件查询 `0x4AF` 得到 **S‑V1.8‑6**。当前反馈为 `0x3A*`，六轴驱动未使能，标准关节和状态帧 `0x2A*` 未出现。 [桌面日志](runs/desktop_console_20261125.log) · [抓包摘要](runs/can0_deploy_preflight_20261125/summary.json) · [固件应答](runs/can0_deploy_preflight_20261125/firmware_query.json)

AgileX 维护者说明 `0x3A*` 已退出 SDK 支持，旧固件切换 Leader/Follower 还存在力矩模式残留问题。本机的 `0x3A*` 字段经法兰 FK 交叉验证，终端直接用已验证的反馈格式显示实测模式和关节状态。 [AgileX 对 `0x3A*` 的答复](https://github.com/agilexrobotics/pyAgxArm/discussions/58) · [旧版切换问题与版本说明](https://github.com/agilexrobotics/pyAgxArm/discussions/53)

在模拟 CAN 传输上验证了目标解析、使能确认、MOVE J 模式确认、六轴位置编码、到位和退出。桌面窗口启动前后的 `can0` TX 计数相同。真机到点测试仍待验证。

随后向 `can0` 直接发送了一帧官方 `0x151` 模式指令。真机通过 `0x3A0` 确认从待机切换到 CAN / MOVE J，六轴驱动在切换前后均未使能。终端已修正为按 `0x3A0` 或 `0x2A1` 的模式字段判断，不再因反馈 ID 拒绝坐标。 [模式切换实测](runs/can_mode_switch_20261125_132431_483703.json) · [SDK 关节控制示例](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/demo/V2/piper_ctrl_joint.py)

直接查询固件得到 J2 限位 `0°–180°`，J3 限位 `−170°–0°`。当前 J2 `−2.190°`、J3 `+1.511°`，均超限，终端会逐轴报出实际阻塞。需先按官方工具核对这两轴零位和姿态，再执行到点。 [六轴实际反馈和固件限位](runs/limit_check_20261125_132816_887673.json)

## 只读影子推理

此命令的 `--target` 使用米。

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B \
  twice_step/piper_reach/sim2real/shadow.py \
  --interface can0 --seconds 8 --target 0.35 -0.15 0.30
```

`feedback.py` 按时间戳聚合关节角、法兰位姿和驱动器状态。实际抓包验证 `0x3A4–0x3A6` 与 `0x3A1–0x3A3` 分别携带关节角和法兰位姿，官方 FK 的 `dh_is_offset=1` 与该机法兰反馈相符。对应的名义模型关节修正为 `q_sim = q_hw + [0,+2,-2,0,0,0]°`，MuJoCo `home` 对应的真机名义角为 `[0,87.954,-75.263,0,0,0]°`。策略末端点沿 `link6` 局部 Z 轴偏移 90.03 mm。 [SDK FK](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/kinematics/piper_fk.py)

上一轮实机影子采样在 8 秒内运行 Actor 199 次，约 25 Hz，`reach_point` 的两条名义计算链最大差 1.414 mm。当前重新接入后，实测 J2 约 −2.190°，换算到仿真为 −0.190°，落在训练 J2 下限外，本次影子采样记录了跳过原因。 [上一轮影子采样](runs/can0_shadow/summary.json) · [当前影子采样](runs/can0_deploy_preflight_20261125/summary.json)

每轮影子采样包含 `summary.json`、`predictions.jsonl` 及压缩原始 `can_frames.jsonl.gz`。用 `shadow.py --replay 路径 --target X Y Z` 可复跑保存的反馈。
