<p align="center">
  <img src="readme-cover.png" alt="小机器人在笔记本前学习，身旁是学习笔记、张量积木和机械臂的温暖插画" width="100%">
</p>

<h1 align="center">🌱 从零开始的强化学习：从 CartPole 到 6 轴机械臂！</h1>

<p align="center">
  <strong>一份持续生长的 RL 实战手账，欢迎拍砖、捉虫、一起折腾 🤖✨</strong><br>
  从看不懂一个张量开始，一路敲到自己的 PPO / SAC，再到让真·六轴机械臂在桌面上推方块、乖乖回位！
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/MuJoCo_&_Warp-64_Parallel_Envs-14B8A6?style=flat" alt="MuJoCo Warp">
  <img src="https://img.shields.io/badge/Stage-PiPER_Push_&_Return-FF6B6B?style=flat" alt="当前阶段：PiPER推块与回位">
  <img src="https://img.shields.io/badge/Feedback-Welcome-F59E0B?style=flat" alt="欢迎批评与建议">
</p>

<p align="center">
  <a href="twice_step/piper_push/">🦾 最新进展：PiPER 推块</a> ·
  <a href="twice_step/piper_push/PUSH_RETURN.md">🔁 推块+自主回位</a> ·
  <a href="first_step/">📚 基础练习</a> ·
  <a href="强化学习指南.txt">🧭 学习路线</a> ·
  <a href="https://github.com/ZzxArthur/rl-learning/issues">💬 给我提建议</a>
</p>

---

## 👋 你好，欢迎来到我的 RL 练级现场！

这个仓库记录了我从零啃强化学习的全过程：写过的代码、踩过的物理穿模坑、半夜跑崩的训练曲线，以及一次次“居然真的动起来了！”的小惊喜。

最早我只是跟着教程手敲代码；现在一边坚持自己搞懂公式、梯度流向和环境设计，一边和 AI 助手搭档（基础算法与环境核心自己写，GPU 并行仿真、评估绘图和真机脚本等重工程由 AI 协助，每处贡献都老实记账），把算法一步步从玩具环境搬到了 **6 轴松灵 PiPER 机械臂**上！

> 🚀 **最新战报（2026-12-08）：机械臂不光会推方块，还学会了“推完松手、自己回家待命”！**
>
> - **纯推块状态版（42 维 SAC + MuJoCo Warp 64 路 GPU 并行，300 万步）**：把一块自己 3D 打印、实测 **36.42 g** 的方块从四个随机方向推入 8 cm 目标区，10 局 CPU 独立评估 **10/10 全部成功**（平均终点误差约 10.9 mm），还顺手给机械臂加上了“别狠砸桌子、别死压方块”的接触力惩罚；扩大初态扰动范围后依然 **9/10 成功**。
> - **推块 → 自主卸力 → 回位待命（52 维 SAC，300 万步）**：全程**不写任何硬编码回位控制器**，完全由同一个 Actor 输出动作！把方块稳稳推进目标区后，机械臂自己抬手撤离、丝滑回到从真机 `can0` 采回来的 `home` 姿态；你在窗口里把方块挪走，它还能重新上前再推一次！300 万步模型在 10 局完整任务评估中拿下了 **10/10 推到位 + 10/10 完整回位**（平均方块误差约 7.8 mm，回位最大轴误差均值约 1.24°）。
> - *诚实声明*：目前推块仍在 MuJoCo 状态仿真阶段，还没有接相机和上真机；持续交互 GUI 的真实手感与下一步视觉接入正在推进中。详细记录见 [学习交接](学习交接.md) 与 [PUSH_RETURN.md](twice_step/piper_push/PUSH_RETURN.md)。

### 🎬 眼见为实：随便“捣乱”也能自己推回去！

<p align="center">
  <img src="twice_step/piper_push/assets/push_return_perturbation_demo.gif" alt="PiPER 机械臂推块、自主卸力回位并在扰动后重新推回目标区的仿真演示" width="90%">
  <br>
  <sub>▲ 52 维 SAC 策略持续推理演示（3.5× 加速）：把方块推入绿色目标区后自主松手回位，受到扰动/挪动方块后立刻重新上前推回原位，全程无硬编码回位脚本！</sub>
</p>

---

## 🎮 练级进度条

| 关卡 | 内容 | 当前状态 | 亮点 / 战绩 |
| --- | --- | --- | --- |
| 🌱 **新手村** | Python / PyTorch / 表格法 RL | ✅ 已通关 | 从张量、TD(0)、Q-Learning 打好地基 |
| 🎯 **策略与值函数** | REINFORCE · DQN (CartPole & LunarLander) | ✅ 已通关 | 独立跑通训练、保存、评估与梯度诊断闭环 |
| 🎲 **PPO 进阶** | 离散 PPO (CartPole) → 连续高斯 PPO (Pendulum) | ✅ 已通关 | CartPole 固定 100 种子稳拿 500 分，迈入连续动作空间 |
| 🌊 **SAC 实战** | 手写 SAC (Pendulum → MuJoCo Reacher) | ✅ 已通关 | 亲手实现双 Critic、自动熵调节，并做速度惩罚对照实验 |
| 🦾 **初探机械臂** | PiPER Reach (PPO / SAC+HER) & Sim2Real 探路 | 🧪 已验证 | 跑通仿真到点；完成真机 `can0` 抓包、FK 校验、双路 DaBai 相机接入与影子推理 |
| 📦 **桌面推块主线** | PiPER Push & 自主卸力回位 (GPU SAC) | 🔥 **正在热练** | 3D 打印实测方块建模、真机初始姿态同步、42 维推块 **10/10**、52 维推块+回位 **10/10** |
| 👀 **视觉 & 真机部署** | 全局/腕部双相机 RGB → 真机 Push Sim2Real | 🔜 下一站 | 先在仿真接通视觉状态，再一步步推向真机桌面！ |

---

## 🗺️ 升级路线图

```mermaid
flowchart LR
    A["🌱 基础与经典算法<br/>REINFORCE / DQN<br/>PPO / SAC ✅"] --> B["🦾 机械臂 Reach<br/>仿真 + CAN/相机探路 ✅"]
    B --> C["📦 桌面推块 Push<br/>42维轻推 + 52维自主回位 🔥"]
    C --> D["👀 视觉策略<br/>全局 + 腕部双相机 🔜"]
    D --> E["🌉 真机 Sim2Real<br/>虚实同步推块 🎯"]
    style A fill:#DCFCE7,stroke:#22C55E,color:#14532D
    style B fill:#DCFCE7,stroke:#22C55E,color:#14532D
    style C fill:#EFF6FF,stroke:#2563EB,stroke-width:3px,color:#1E3A8A
    style D fill:#FFF7ED,stroke:#FDBA74,color:#7C2D12
    style E fill:#F5F3FF,stroke:#C4B5FD,color:#4C1D95
```

代码能跑通、单条件拿高分、多条件稳住不翻车、真正搬上真机——这四件事我都老老实实分开记账，绝不拿一次漂亮的曲线吹成“全自动通用机器人” 😄。

---

## 📂 仓库藏宝图

| 入口 | 里面装了什么？ |
| --- | --- |
| [📦 twice_step/piper_push/](twice_step/piper_push/) | **当前主战场！** PiPER 桌面推块仿真、3D 打印方块 STL/SCAD、MuJoCo Warp 64 路 GPU SAC 训练、接触力分析报告，以及最新的 [推块+自主回位任务](twice_step/piper_push/PUSH_RETURN.md)。 |
| [🦾 twice_step/piper_reach/](twice_step/piper_reach/) | 6 轴 PiPER Reach 任务（PPO / SAC+HER）与 [Sim2Real 真机终端](twice_step/piper_reach/sim2real/README.md)（`can0` 通信、双相机显示、影子推理）。 |
| [🛠️ twice_step/](twice_step/) | 从 `reinforce_cartpole`、`dqn_LunarLander-v3`、`ppo_pendulum` 到 `sac_reacher` 的全部算法项目实战。 |
| [📚 first_step/](first_step/) | 最初按学习顺序攒下的基础练习，保留了不少调试碎碎念和实验输出。 |
| [🧭 强化学习指南.txt](强化学习指南.txt) | 长期学习地图与阶段验收标准。 |
| [📍 学习交接.md](学习交接.md) & [🗂️ 历史记录.md](历史记录.md) | 详细的任务交接、贡献边界、实验踩坑日志与历史档案。 |
| [🧵 强化学习发展主线](强化学习发展主线_逐页要点与讲稿.md) | 按问题演进梳理的 RL 算法脉络与笔记。 |

---

## 💬 欢迎捉虫，也欢迎一起卷！

我还在一路摸索的路上，不管是**奖励函数设计得不够优雅、物理接触参数设得太粗糙、代码结构有坑**，还是**真机 Sim2Real 的避坑经验**，都非常欢迎直接在 [Issue](https://github.com/ZzxArthur/rl-learning/issues) 里喊我！

如果你也在从零学强化学习或者折腾机械臂，欢迎 Star 一起互相监督、交流踩坑心得～

<p align="center">
  <strong>感谢路过、点开、甚至愿意帮忙挑刺的你！🌻🤖</strong><br>
  <sub>封面为 AI 辅助生成的学习主题插画。</sub>
</p>

<!--
Cover asset: readme-cover.png (2172 × 724)
Generation mode: built-in image_gen, using the imagegen skill.
Final generation prompt:
Use case: illustration-story. Asset type: wide panoramic GitHub README cover, approximately 3:1 aspect ratio. Primary request: an original, friendly illustration for a beginner's personal reinforcement-learning and robotics learning journal. Scene/backdrop: a warm off-white, uncluttered study space. Subject: a curious little robot learning at a laptop beside an open notebook, with a small tabletop robot arm exploring colorful blocks; subtle floating neural-node and tensor-grid motifs connected by a gently dotted learning path. Style/medium: polished editorial illustration with soft three-dimensional forms, rounded shapes, tactile matte surfaces, carefully drawn playful details. Composition/framing: wide horizontal banner with balanced spacing, complete subjects visible, generous breathing room and clean margins; readable when displayed at GitHub README width. Lighting/mood: soft warm light, curious, lively, modest, welcoming, beginner-friendly. Color palette: warm off-white ground with teal, periwinkle, and coral accents. Constraints: conceptual illustration of learning aspirations, not a technical achievement claim; opaque background; absolutely no text, no letters, no numbers, no logos, no watermarks.
-->
