# PiPER 状态版 Push

本项目从桌面方块短距离平推开始，后续沿用同一实物场景接入视觉。策略第一阶段接收关节、末端、方块和目标状态。当前先推进 MuJoCo 状态版，虚实同步作为后续部署候选方案。

新增完整任务：[推块后自主卸力、回位并持续响应新方块状态](PUSH_RETURN.md)。使用单独的52维SAC任务和训练目录，保留下面原来的42维纯推块模型；连续推理的机械臂动作全部由Actor输出。

## 运行场景

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/scene.py
```

`build_scene` 加载现有 PiPER 模型、桌面、具有自由关节的打印方块及绿色目标区，返回 MuJoCo 模型和运行状态。默认优先加载同目录 `initial_state.json` 保存的真机初始姿态，文件缺失时使用预推姿态。面向桌内，方块和目标区均在基座中心前方 20 cm。方块从中线右侧 4 cm 的 `(4, 20, 0.3)` cm 出发，向左推到 `(−4, 20, 0.3)` cm，绿色桌面标记的边长为 8 cm。

2026-11-30 从 `can0` 只读采集 200 组稳定反馈，保存的真机原始六轴角度为 `[90.680, -1.778, 1.960, -0.988, 13.566, 3.979]`°，夹爪开度为 6.30 mm。按现有运动学映射，J2 加 2°、J3 减 2°后写入 MuJoCo；夹爪两侧滑动关节分别设为开度的一半及其负值。运动学校验和坐标数值保存在 [初始状态快照](initial_state.json)，采样期间 CAN 发送增量为零。MuJoCo 名义法兰位置与反馈相差约 1.42 mm，静置 2 秒后初始关节姿态保持稳定。[同步后的场景](assets/initial_pose_from_can.png)

这份文件表示单次采集的初始状态。用户环境中的 `build_scene()`、`initial_qpos.copy()` 与 `initial_ctrl.copy()` 会采用这组状态。`contact_demo.py` 显式调用 `build_scene(use_recorded_start=False)` 使用其已验证的预推姿态和固定轨迹。

场景采用打印件的 STL 凸网格作为碰撞几何，毫米导入时换算为米。模型的 `nq=15`、`nv=14`、`nu=7`。手指碰撞使用完整可见网格的凸包。方块与桌面、手指的接触时间常数暂取 0.008 秒、阻尼比 1，属于仿真设计参数，需结合实际接触校正。

## 评估与可视化

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/evaluate.py
```

优先读取同目录的 `sac_contact_randomized_best.pt`；新模型尚未生成时，继续使用历史 `sac_directional_best.pt`。先用 10 个不重复随机种子评分，再从其中随机选 5 局，在一个 MuJoCo 窗口中按原动作序列依次回放。推理默认从 Actor 的策略分布采样动作，并以每局种子设置 Torch 采样种子；添加 `--deterministic` 可切换到 `tanh(mean)` 均值动作，原 `--stochastic` 参数仍可使用。成功依据环境中连续 10 步到位停稳的判定，另行统计掉落与超时、总奖励和最终 XY 平面误差。逐局记录及汇总覆盖保存到 `evaluation_results.json`。添加 `--no-render` 可只评分，`--checkpoint` 可指定历史权重路径，`--output` 可将记录写入指定文件。

评估从权重恢复网络结构、随机初态和奖励配置。旧权重保持单层 256 Tanh、固定初态及旧奖励；新权重使用三层网络和扰动初态。随机环境评估按方块位于目标右、左、上、下依次轮换；10 局对应 3/3/2/2 局，另行汇总各侧成功率。方块的径向、切向位置和关节角仍由种子随机生成。回放保存并复用 `seed + reset_options`，恢复原初态及原动作序列。结果记录初始方块位置、关节角和桌力/下压力的均值与峰值。初态采样随机性与策略动作采样随机性是两件事，当前没有额外外力或传感器噪声测试。观测仍为 42 维、动作为 6 维。不同奖励版本的总奖励不宜直接横比，应比较成功率、终点误差和接触载荷。评估文件主要代码由 AI 助手完成。

### 逐局接触力曲线

已保存 [本轮 10 局力图册](checkpoints/full_gpu_3m/force_report/index.html) 和 [诊断记录](checkpoints/full_gpu_3m/force_report/README.md)。图中展示机械臂碰桌载荷及向下压块力，保留每 0.002 秒物理子步的原始峰值，灰区表示结束前 0.4 秒；阈值来自该权重的奖励配置，属于免罚线，不是官方限力值。查看其他权重时，在评估命令中加入 `--record-forces`，再运行绘图脚本。

本轮复用刚才评估的相同种子、初态选项和策略采样方式：

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/evaluate.py --reference twice_step/piper_push/checkpoints/full_gpu_3m/evaluation_best_10.json --num-episodes 10 --num-visualize 0 --no-render --record-forces --output twice_step/piper_push/checkpoints/full_gpu_3m/evaluation_best_10_forces.json
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/plot_evaluation_forces.py --evaluation twice_step/piper_push/checkpoints/full_gpu_3m/evaluation_best_10_forces.json --output-dir twice_step/piper_push/checkpoints/full_gpu_3m/force_report
```

子步记录默认关闭，本轮只增加可选记录与绘图，没有修改奖励、动作、成功条件或模型。绘图文件主要代码由 AI 助手完成。

2026-12-06 已用相同权重、种子和方向完成 [扩大初态范围的10局评估](checkpoints/full_gpu_3m/perturbation_large_10/README.md)：关节候选扰动从±5°改为±10°，方块径向偏移从7–9cm改为4–12cm，切向偏移从±1cm改为±2cm。本次9/10成功，原范围10/10；逐局力曲线见 [扩大扰动力图册](checkpoints/full_gpu_3m/perturbation_large_10/forces/index.html)。范围包括更近和更远的位置，不能理解为每局都更难；目标仍固定，没有额外施加外力。

`evaluate.py` 的 `--joint-noise-deg`（度）、`--block-offset-min`、`--block-offset-max`、`--block-lateral-jitter`（后三项单位米）仅覆盖评估环境。`--reference` 恢复参考评估的实际初态配置、种子、方向与采样动作方式，显式参数优先；不传覆盖参数或参考文件时仍沿用权重保存的训练配置。

## GPU 并行版：物理、奖励、经验池和 SAC 更新

```bash
twice_step/piper_reach/.venv_mjwarp/bin/python -B -u twice_step/piper_push/train_gpu.py
```

复用已安装的 MuJoCo Warp 3.16.0、Warp 1.19.0 和 PyTorch 2.14.1 CUDA 环境。`train_gpu.py` 顶部集中设置参数；`gpu_env.py` 在 GPU 上并行推进物理、计算 42 维观测和原奖励、随机化并重置完成的环境；`gpu_replaybuffer.py` 将 30 万条转移保留在显存。网络沿用当前 Actor/Critic 和 SAC 公式。CPU 仍负责 Python 调度、日志与权重保存；每个阶段的 10 局随机策略评估继续使用独立 CPU MuJoCo，检验 GPU 训练策略在原环境中的表现。[官方 MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) · [官方 API](https://mujoco.readthedocs.io/en/stable/mjwarp/api.html)

默认 64 个并行环境，总计 3,000,000 条转移（不是每个环境各 300 万）。每并行步产生 64 条转移并进行 64 次 batch=256 的 SAC 更新，保持预热后每条转移对应一次更新。预热从 5000 对齐为 5056 条，因此计划总更新数为 2,994,944。可以通过 `--num-envs`、`--steps`、`--gradient-steps` 调整；更改更新次数会改变学习预算，不能只按环境步数比较。GPU 经验池使用有放回均匀采样，原 CPU 池使用无放回采样，二者并非逐次相同的实验。

手指—方块的凸几何距离使用官方 distance sensor；碰桌力和向下压块力依然每个物理子步累计，再计算 20 子步平均成本。关节扰动与方块四侧随机化在 GPU 上完成，穿入检查和局部重置保留。终局观测先入经验池，再重置，超时仍保留 TD bootstrap。MuJoCo Warp 使用单精度和不同的接触求解实现，接触力和长轨迹不保证与 CPU 逐位相同；当前 capsule–mesh 配对的 GPU 多点接触支持存在限制。不能据此宣称 GPU 训练自动改善成功率。

正式产物默认存入 `checkpoints/full_gpu_3m/`：`training_config.json`、`training_episodes.csv`、阶段权重与评估、`latest.pt`、`best.pt` 和 `final.pt`。`best.pt` 由 CPU 阶段评估选择；添加 `--no-eval` 后不会生成最佳模型。输出目录已有训练记录时要求使用新的 `--output-dir`，防止覆盖正式训练。检查点包含 Actor、Critic、目标网络、优化器及 log_alpha，未保存经验池及环境状态，目前没有精确续训入口。新权重可沿用原评估界面：

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/evaluate.py --checkpoint twice_step/piper_push/checkpoints/full_gpu_3m/best.pt
```

原 `train.py` 和现有训练权重保留。单环境 CPU 物理版正在运行时无法原地转换为 GPU 并行版，后者需要新进程和新的训练轮次。上述三个 GPU 文件主要代码由 AI 助手完成。

已完成真实 CUDA 验证：64 环境入口采集 8192 条转移、执行 3136 次更新并保存有限权重；另用 8 环境跑通逐局 CSV、120 次更新与 10 局原 CPU 环境评估。局部重置、成功/超时/掉桌、接触归并和凸几何距离检查通过。64 环境零动作的纯环境短测约 5057 条转移/秒，此数字不包含 SAC 更新、评估或日志，不能用它估算完整训练耗时。测试权重、日志及评估文件使用临时目录，验证后已清理；正式学习效果尚待长期训练验证。

## 单环境配置：三层网络、接触成本与随机初态

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/train.py 2>&1 | tee twice_step/piper_push/contact_randomized_training.log
```

本轮使用 300 万步配置，实际进度以正式日志及阶段评估为准。`train.py` 保持直接展开的训练循环，顶部集中设置网络、随机初态、力惩罚及 SAC 参数。

- Actor：`42 → 512 → 256 → 256`，各隐藏层 ReLU，独立输出六维 mean 和 log_std。
- 每个 Critic：`48 → 512 → 256 → 256 → 1`，各隐藏层 ReLU；仍有两在线 Q 和两目标 Q。结构接口参考 [SB3 SAC](https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/sac/policies.py)，没有引入 SB3 依赖。
- 目标保持 `(-4,20,0.3)` cm。方块在目标四侧等概率采样，径向距离 7–9 cm、切向偏移 ±1 cm。上/下分别对应基座 +Y/−Y。
- 初始六关节在“记录姿态 ±5°”与合法关节范围的交集内直接均匀采样。J2/J3 接近限位，实际扰动不对称；不先采样再裁剪。采样后同步 qpos/ctrl、清零速度，并排除初始机器人穿入超过 0.5 mm 的状态；最多尝试 64 次，失败明确报错。使用 Gymnasium 的 `self.np_random`，首次设种子、后续延续序列，参见 [Farama Fetch 初态实现](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/main/gymnasium_robotics/envs/fetch/fetch_env.py)。

`_get_contact_loads()` 对每个物理子步分别统计机器人与桌板/桌架的直接接触载荷、机器人对方块的向下压力。排除固定底座、安装板、地面以及方块与桌面的支撑力。下压力由世界坐标的负 Z 分量计算；法向力不能直接当成世界 Z。坐标变换与受力体符号按 [MuJoCo 官方实现](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_core_smooth.c) 核对。

```text
r_table = -0.2 * mean(clip((F_table - 1 N) / 20 N, 0, 1))
r_down  = -0.2 * mean(clip((F_down - 0.5 N) / 5 N, 0, 1))
```

mean 是一个控制周期内 20 个物理子步的平均。每项成本范围为 [-0.2,0]；上限只控制奖励尺度，不是物理限力。保留原始接触力均值和峰值，正常水平推力不计入向下压力。旧总推块力项 `kf`、方块平放和速度项继续保持零。两个新力系数在环境默认值中也为零，以保持历史权重评估可复现；新训练显式开启。

同时记录关节目标与实际角度的最大误差、驱动力矩范数、关节速度范数，辅助检查持续顶住不动。接触惩罚不能保证消除电机堵转。当前腕部仍用 capsule 近似碰撞几何，局部与可见网格约有 5–8 mm 差异；执行器力矩上限仍沿用原资产，真机迁移前需核对。

SAC 训练预算为 3,000,000 环境步，batch 256，经验池 300,000，预热 5000，三个学习率 3e-4，gamma=.99、tau=.005、初始 alpha=.2、目标熵 -6。每 100,000 步保存至 `checkpoints/contact_randomized_gpu_3m/` 并评估 10 局。最新和最佳 Actor 分别为 `sac_contact_randomized_checkpoint.pt`、`sac_contact_randomized_best.pt`。逐局指标和奖励分解写入 `contact_randomized_training_episodes.csv`，实际启动配置写入 `contact_randomized_training_config.json`，结束曲线为 `training_contact_randomized_rewards.png`；旧训练产物保持原路径。

新网络参数量为 Actor 222,220、每个 Critic 222,465。已完成 128 次真实 CUDA 更新及新模型 CPU 评估；随机初态和力的几何/符号检查通过。这些验证不能证明新策略的学习效果或四个方向均可完成。此轮网络构造、初态采样、力奖励、训练记录与评估适配主要由 AI 助手完成，用户原 SAC 更新算法保留。

## 历史方向引导训练：100 万步 GPU SAC

该轮源码与资产保存在 `checkpoints/directional_gpu_1m/source_snapshot.zip`，当前 `train.py` 已用于上面的新配置。

`env.py` 默认采用 `directional` 奖励。令方块到目标的平面单位方向为 `u`，TCP 相对方块的平面偏移为 `offset`，`behind=dot(offset,-u)`。正数表示末端位于能够朝目标推的后侧，横向偏差为 `norm(offset+u*behind)`。本轮在原目标距离、动作成本和成功奖励基础上加入：

- 接近：`-2 * gap`，`gap` 是两根实际手指碰撞凸包到方块的最小非负距离。
- 方向：`-2 * lateral - 3 * max(-behind, 0)`，减少横向偏移和位于错误推侧的情况。
- 高度：`-2 * abs(TCP_z - (block_z + 0.013))`。13 mm 是当前直立夹爪的几何参考偏移，不能解释为所有手腕姿态下的真实接触点。
- 推进：`20 * (上一步目标距离 - 当前目标距离)`，向目标移动获得正值，远离获得负值。

距离单位均为米。整块进入目标区且高度正确后，关闭接近、方向和 TCP 高度引导，让策略能够停止推挤并等待方块停稳。平放、速度、力惩罚本轮保持关闭；接触载荷继续统计。奖励各项在 `step()` 的 `info` 中分别返回。这里使用的是 MuJoCo 凸几何距离，参见 [mj_geomDistance](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-geomdistance)。

网络保持原来的单层 256 单元 Tanh。训练种子 42，1,000,000 环境步；Actor、Critic 和 alpha 学习率均为 3e-4，batch 256，经验池 100,000 条转移，随机预热 5000 步，之后每环境步更新一次，gamma=0.99、tau=0.005、初始 alpha=0.2，自动熵目标改为 `-action_dimension=-6`。基础超参数参考 [Stable-Baselines3 SAC 官方实现](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/sac/sac.html)，奖励及预热长度是本任务的实验选择。

Actor、两在线 Critic、两目标 Critic、alpha 及训练 batch 在 CUDA 上计算；MuJoCo 物理、经验池与阶段评估仍在 CPU。单环境的小网络未必因 GPU 而加速，这轮以实际日志的步/秒为准。

每 100,000 步保存 `checkpoints/directional_gpu_1m/step_*.pt`，更新 `sac_directional_checkpoint.pt`，用相同的 10 个随机动作种子做阶段评估。阶段评估后恢复 CPU、CUDA、NumPy、Python 随机数状态；记录位于同目录的 `evaluation_*.json` 和 `evaluation_history.json`。`sac_directional_best.pt` 按成功次数优先、其次平均终点误差的规则保留最佳已评估阶段。它保存 Actor，不能据此恢复优化器和经验池。

正式日志 `directional_training.log`，逐局记录和奖励分解 `directional_training_episodes.csv`，启动配置 `directional_training_config.json`；结束时生成每 10 局平均奖励图 `training_directional_rewards.png`。本轮奖励函数、GPU 接入、训练记录和评估配置恢复主要由 AI 助手完成。固定场景的阶段评估用于检查训练变化，不能代表任意初态或任意目标的成功率。

## 历史原奖励长训练

此前使用最初的 `-d_hand - 5*d_goal - 0.01*mean(action**2) + is_success`。新增惩罚的 `kz`、`kt`、`kv`、`kw`、`kf` 均为 0，接触力接口继续记录载荷。该轮使用 CPU 单线程、种子 42 和 400,000 环境步，网络与 SAC 更新沿用当时配置。

每 40,000 步在 `checkpoints/original_reward_400k/` 保存阶段 Actor，并更新最新权重 `sac_original_long_checkpoint.pt`。已完成训练的阶段历史及 `sac_original_long_best.pt` 来自此前的一次均值评估；后续修改评估模式不会追溯替换这些历史权重。它们不是可恢复优化器和经验池的完整训练快照。

长训练日志为 `original_long_training.log`，启动配置与旧权重校验值在 `original_long_training_config.json`，每 10 局平均奖励曲线在训练结束时保存为 `training_original_long_rewards.png`。此前平放训练的 `sac_flat_checkpoint.pt`、`training_flat_rewards.png` 和最初的 `sac_checkpoint.pt` 均保留。可通过 `--checkpoint` 显式选择历史权重。阶段记录主要由 AI 助手完成。

## 轻推奖励

`env.py` 的 `_get_contact_loads()` 同时保留机械臂 `link1`～`link8` 与方块各接触点力大小的和，排除桌面支撑力。`step()` 在每个物理子步读取一次，将超过 `self.fmax` 的部分取控制周期平均，奖励中加入 `-self.kf * mean_excess_force`。当前 `fmax=1 N`、`kf=0`，这一总力惩罚关闭；此前对照的启用值为 `kf=0.01`。本轮仅启用前述桌子接触和垂直下压两项。

`step()` 返回的 `info` 包含本控制周期的 `push_force_peak_N`、`mean_excess_force_N` 和 `reward_force`。接触力只用于奖励和统计。该项是软惩罚，实际接触力可能超过阈值；关节驱动力矩上限及 CAN 真机控制没有在此修改。改变奖励后需要重新训练才能检验策略是否学会轻推。接触力接口及其接入主要由 AI 助手完成。

## 打印方块

导入 [STL](assets/push_block_50x50x30mm.stl)，按毫米和 100% 比例打印。[OpenSCAD 源文件](assets/push_block_50x50x30mm.scad)可调整尺寸。

| 项目 | 本轮设计 |
| --- | --- |
| 外形 | 50 × 50 × 30 mm，棱边 1 mm 倒角 |
| 材料 | 单色 PLA，优先选与桌面有明显颜色差异的材料 |
| 喷嘴与层高 | 0.4 mm 喷嘴，0.2 mm 层高 |
| 壁与封顶 | 3 圈墙，顶面和底面各 5 层 |
| 填充 | 30%，螺旋体填充 |
| 摆放 | 50 × 50 mm 面平放在打印板上，Z 高度为 30 mm |
| 支撑 | 此几何可以直接打印 |

用户实测方块质量为 36.42 g，仿真采用 0.03642 kg。方块与桌面均暂用滑动摩擦系数 0.5，属于仿真起始假设，后续需结合实际滑动表现核对。

## 场景坐标

两张 160 × 60 × 73.5 cm 的桌子沿 160 cm 长边拼放，总台面为 160 × 120 cm。每张桌板有独立的圆角碰撞面、木纹和白色金属架，两桌在中央齐平。按实测总高放置地面，黑色固定板顶面与基座安装面同为 Z = 0，木桌面在 Z = −1.2 cm，地面在 Z = −74.7 cm。方块中心高出桌面 1.5 cm，对应基座坐标 Z = 0.3 cm。[双桌场景实渲图](assets/workbench.png)

照片中靠夹具的长边为前边。用户量得黑色安装板左边到左桌边约 72 cm、右边到右桌边约 61.5 cm，对应板宽约 26.5 cm。摆放预览时暂按第一轴在板宽中央，因此轴心到左边约 85.25 cm。依照片暂按固定板前沿与前桌边齐平，轴心在前桌边内侧 5 cm。按正面实物照片，折叠姿态下夹爪朝桌内、肘部伸出前边。对应桌内方向为基座 +Y，正对桌内时左手侧为基座 −X。三个安装参数位于 `scene.py`。[正面姿态对照图](assets/workbench_arm_front.png)

松灵 PiPER 用户手册第 32 页给出固定板外形 260 × 100 × 12 mm、4 个 M5 孔及 70 × 70 mm 孔距。项目中的 STL 由尺寸图重建，外圆角、中央孔径和槽的纵向位置按图估算。外形参与碰撞，孔槽只用于显示。桌沿上的两只 G 型夹未纳入模型。[松灵官方手册 §2.5](https://cdn.shopify.com/s/files/1/0551/0630/6141/files/PIPER_Product_User_Manual_EN_1.pdf?v=1794214904#page=32) · [单页图纸](assets/desktop_mount_drawing.pdf) · [单页图纸下载来源](https://agilex.ecletiq.com/assets/docs/piper/Desktop-Mounting-Base.PDF) · [重建源文件](assets/desktop_mount.scad) · [仿真网格](assets/desktop_mount.stl)

桌板厚 2 cm、平面圆角半径 3 cm、上下棱倒角 1 mm、白色方管和横梁位置均按照片估计。尺寸与桌架几何集中在 [workbench.py](workbench.py)。当前双桌上复跑固定推块轨迹，向左移动 8.08 cm，最终平面误差 1.61 mm，整块进入目标区并稳定停留；越出桌边的方块会落到下方地面。

MuJoCo 模型和状态数值使用米、千克、弧度。STL 几何的毫米数值导入 MuJoCo 时需乘 0.001。

## 当前教学任务

`scene.py` 与 `contact_demo.py` 的主要代码由 AI 助手完成。`scene.py` 负责模型与物体接入，`contact_demo.py` 使用固定关节轨迹检查接触。用户指出需要亲自学习环境和奖励的实现，当前已创建 `env.py`，由用户实现 `PiperPushEnv`、状态观测、动作执行、奖励与终止。

先讲清 `reset`、`step`、状态读取和奖励计算之间的数据流，再由用户写第一版奖励函数。导入语句和必要配置在聊天中给出，空文件留给用户编写。学习环境构建与接触调参按各自证据推进。

2026-11-30 用户指出可见手指穿入方块。核对发现原资产手指碰撞盒厚约 5 mm，而可见网格最厚约 24.5 mm。旧起始姿态下，完整手指网格已与方块重叠约 3.8 mm，旧碰撞盒的距离检查未覆盖该缺口。先前 1.271 mm 的全场最大接触穿入主要来自方块初始下落接触桌面的瞬间。

已在 Push 场景内替换手指碰撞几何，重新设置预推姿态与固定轨迹，并让方块从桌面静置高度开始。修正后的演示中方块沿 Y 移动约 8.053 cm，最终平面误差约 1.09 mm、最大倾斜约 0.099°、全场最大接触穿入约 0.126 mm，整块进入目标区并稳定停留的检查通过。独立完整手指网格距离检查也通过。[修正后近景](assets/contact_fixed.png)

该结果来自固定关节轨迹，策略训练待接入。

## 后续部署候选方案与虚实同步

本节是待实现的部署界面设计。复用 PiPER 模型和已知尺寸的打印方块，以真实反馈更新 MuJoCo 中的状态。

| 数据 | 真机来源 | MuJoCo 中的用途 |
| --- | --- | --- |
| 机械臂关节角、速度 | `can0` 反馈，沿用已核对的关节坐标映射 | 更新机械臂姿态和策略状态 |
| 方块位置与朝向 | 全局相机检测和相机到基座的坐标变换 | 更新方块位姿，连续观测用于估计速度 |
| 目标区域 | 操作员在 MuJoCo 桌面上选择 | 转成基座坐标；区域中心可作为状态策略的目标 |
| 执行动作 | 接收当前真实状态和目标的 Push 策略 | 经已有 CAN 控制接口下发关节指令，再由反馈确认运动 |

目标选择可以用 MuJoCo 的 `mjv_select` 将鼠标位置投射到桌面。区域位于基座坐标 Z=−0.012 m 的桌面，方块中心的目标高度是 0.003 m。选择结果先显示给操作员确认，确认后才进入目标执行。

显示场景用实测状态更新 `qpos` 并调用 `mj_forward`。训练和预演使用独立的仿真数据，避免预测状态覆盖正在显示的真实反馈。界面需要显示反馈与视觉测量的时间，定位丢失时标明方块状态过期。同步能对齐可观测状态，接触摩擦、执行器响应和延迟仍需结合实际推行验证。

接入前核对关节零位映射，并完成新安装条件下的全局相机到基座外参、桌面平面和方块高度检查。早先含 14.6 cm 垫高的外参作为历史参考。已有相机出厂内参在对应分辨率下可作为核对起点。

2026-11-30 检查时，系统枚举到腕部相机，全局相机未出现在设备列表。`can0` 为 UP，在一次 1.5 秒的只读检查中接收帧数为零。这些是当时的接入状态，完整虚实同步尚未验证。

[MuJoCo 鼠标三维拾取接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mjv-select) · [现有关节反馈与影子推理](../piper_reach/sim2real/shadow.py)
