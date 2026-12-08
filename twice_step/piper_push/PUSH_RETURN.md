# 推块、卸力、回位与持续推理

这次任务的完整行为是：策略把方块推入固定目标区，自己输出动作撤离并回到固定 home 姿态，然后继续待命。人在窗口中移动方块后，策略根据新状态再次推块。阶段判定由环境根据坐标、速度与接触条件计算；所有机械臂动作仍由同一个 SAC Actor 输出，没有添加回位轨迹控制器。

## 成功与阶段

推块阶段沿用原来的目标区域：整个方块投影进入8cm目标区，高度偏差小于5mm，线速度小于0.01m/s、角速度小于0.1rad/s，连续保持10个控制步。达到后切到回位阶段，暂不结束这一局。

完整成功还要求：

- 六关节相对固定home的最大角度误差小于2°。
- 六关节速度向量范数小于0.1rad/s。
- 两根手指与方块的最小碰撞几何距离至少1cm。
- 整个控制周期内，机器人碰桌力峰值不超过1N、向下压块力峰值不超过0.5N。
- 方块仍满足前述到位停稳条件，以上条件连续保持25步，即1秒。

这两条力线是任务奖励的免罚线，不是官方硬件限力标准。home是`initial_state.json`装载后、添加初态扰动前的固定六轴姿态，不是每局带扰动的起点。

训练完成整套动作后结束一局；持续推理则留在“回位/待命”阶段。方块被移出完整目标区域时重新进入推块阶段。完成次数只在第一次满足完整条件时加一，持续待命不会重复计数。连续推理不在成功或时间到达后调用reset；方块掉桌仍会结束当前运行。

## 网络、观测和奖励

沿用Actor和双Critic的`512→256→256` ReLU隐藏层、六维关节增量动作。观测从42维扩到52维：

| 切片 | 内容 |
|---|---|
| `0:42` | 原关节、关节速度、TCP、方块、目标、控制目标、方块姿态和速度 |
| `42:48` | `(home_qpos - qpos[:6]) / pi` |
| `48:50` | 推块/回位阶段的二位one-hot |
| `50` | 到位停稳步数/10，截到1 |
| `51` | 回位稳定步数/25，截到1 |

推块阶段保留原方向、接近、高度、目标和动作项，移除原来每步+1的局部成功奖励。回位阶段停止接近方块的位置引导，改为回位误差、撤离距离和关节速度成本。回位/撤离成本均为非正值，接近目标时趋近零，完整完成一次给100奖励，避免靠正的待命奖励故意拖延结束。

两个阶段都增加不封顶的平均超额桌力/下压力线性成本，原有力项仍保留；这只是奖励设计，是否能学会轻推与回位需以新训练结果验证。完整配置集中在`train_return_gpu.py`的`return_config`和`reward_config`。

训练中25%的重置是回位课程：方块已经到位，手臂从home±20°与限位的交集内采样并排除初始穿入，让Actor有机会先学习回位。正式评估始终从完整推块起点开始，不把课程起点计作完整任务成功。

## 文件与运行

| 文件 | 职责 |
|---|---|
| `return_env.py` | CPU任务、52维观测、两阶段奖励和持续运行条件 |
| `gpu_return_env.py` | 复用既有GPU物理与接触计算，镜像CPU任务语义 |
| `train_return_gpu.py` | 可直接阅读的GPU SAC训练循环和集中配置 |
| `evaluate_return.py` | 分别报告“曾推到位”与“完整推块+回位”成功率 |
| `live_return.py` | 不重置场景的交互式连续Actor推理 |

新训练默认64个并行环境、300万条总转移、30万经验池、batch256，每条转移约一次更新。Actor从原`full_gpu_3m/best.pt`迁移：新增10个输入列初始为零，迁移瞬间保留原Actor输出；Critic、优化器和经验池重新初始化。这是新任务训练，不是恢复旧训练。原纯推块源码、权重和评测均保留。

```bash
twice_step/piper_reach/.venv_mjwarp/bin/python -B -u twice_step/piper_push/train_return_gpu.py
```

正式目录为`checkpoints/push_return_gpu_3m/`，每10万步保存并做10局CPU完整任务评估。最佳权重按完整成功数优先选择，然后比较推块成功数、回位误差和方块误差。

有新权重后评估：

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/evaluate_return.py --checkpoint twice_step/piper_push/checkpoints/push_return_gpu_3m/best.pt --num-episodes 10 --num-visualize 5 --record-forces
```

持续推理：

```bash
/home/hatepp/miniconda3/envs/piper/bin/python -B twice_step/piper_push/live_return.py --checkpoint twice_step/piper_push/checkpoints/push_return_gpu_3m/best.pt
```

默认连续推理使用均值动作；加`--stochastic`从策略分布采样。终端输入`block 4 20`把方块平放到基座坐标系的(4,20)cm，仅修改方块位置/姿态与速度，保留手臂位置和控制目标。`status`查看阶段、回位误差与力，`quit`退出。也可使用MuJoCo原生鼠标扰动。参见[官方passive viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer)与[鼠标扰动说明](https://mujoco.readthedocs.io/en/stable/programming/visualization.html#perturbations)。此入口仅仿真，未连接真机或相机。

## 参考设计与验证边界

2026-12-06检索了两个官方开源项目：[ManiSkill](https://github.com/mani-skill/ManiSkill)（页面约3.6k stars，Apache-2.0）和[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)（约2.4k stars，Apache-2.0）。两者都有GPU机器人任务与活动中的issue/PR；精确最新提交时间因GitHub接口限流未核实。

ManiSkill的[SO100抓取并回到rest pose任务](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/digital_twins/so100_arm/grasp_cube.html)展示了按任务阶段设置接近、完成操作和回位奖励的设计，但依赖SAPIEN，其资产和碰撞结果不能直接当作本项目的验证。MuJoCo Playground提供MuJoCo/Warp体系的官方任务，当前版本与旧RSS2025目录有区分；本项目继续复用已安装和核对的MuJoCo Warp实现，没有引入新框架依赖或复制不匹配的控制器。

已通过CPU物理状态与接口检查：原42维观测前缀保持相同；到位10步不再提前终止；回位保持完成只计数一次；连续模式超过训练时限仍运行；仅移动方块能重新进入推块阶段并再次计数，期间没有重置手臂。评估接口还验证了“推到位但未完成回位”会报告完整成功为0。

这些检查证明任务逻辑和接口可运行，不证明训练后的Actor已经完成连续推块回位。GPU短更新、CPU/GPU对齐和正式学习效果应分别核对；不能用手工把场景摆成成功状态的接口检查代替策略评估。临时验证模型和输出使用临时目录，验证后清理。

最终奖励公式的20步CPU/GPU对照中，阶段和回位计数一致，奖励最大差8.47e-7；实际CUDA训练入口完成320条转移、64次更新，Actor/Critic参数有限，检查点恢复为正确52维配置。正式300万步训练已于2026-12-06启动，PID、启动命令及旧Actor哈希见`checkpoints/push_return_gpu_3m/run_manifest.json`；该目录另存源码/资产快照和`training.log`。目前这些短检查不能代替正式完整任务评估，持续GUI中的已训练行为也尚待验证。

本文件主要内容由 AI 助手完成。
