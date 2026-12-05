"""从正式日志绘制训练奖励及阶段评估，保留原始 CSV/JSON。"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


directory = Path(__file__).resolve().parent
csv_path = directory / "directional_training_episodes.csv"
evaluation_path = directory / "checkpoints/directional_gpu_1m/evaluation_history.json"
window = 100  # 向后看 100 个已完成训练局；前 99 局不绘制均线。
with csv_path.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
evaluations = json.loads(evaluation_path.read_text())
steps = np.array([int(row["environment_steps"]) for row in rows])
rewards = np.array([float(row["reward"]) for row in rows])
successes = np.array([row["success"] == "True" for row in rows], dtype=float)
kernel = np.ones(window) / window
reward_mean = np.convolve(rewards, kernel, mode="valid")
success_mean = np.convolve(successes, kernel, mode="valid") * 100
evaluation_steps = np.array([row["training_env_steps"] for row in evaluations])
evaluation_rewards = np.array([row["mean_reward"] for row in evaluations])
evaluation_sd = np.array([row["std_reward"] for row in evaluations])
evaluation_success = np.array([row["success_rate"] for row in evaluations]) * 100

with plt.rc_context({"font.family": "Noto Sans CJK SC", "font.size": 11,
                     "axes.unicode_minus": False}):
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, layout="constrained")
    axes[0].scatter(steps / 10000, rewards, s=4, color="#777777", alpha=0.23,
                    label="训练每局奖励")
    axes[0].plot(steps[window - 1:] / 10000, reward_mean, color="#0072B2",
                 linewidth=2, label="训练最近100局均值")
    axes[0].errorbar(evaluation_steps / 10000, evaluation_rewards,
                     yerr=evaluation_sd, color="#B24700", marker="D", linestyle="--",
                     capsize=3, linewidth=1.5, label="阶段评估10局均值 ± 标准差")
    axes[0].set(ylabel="每局累积奖励（越高越好）", title="奖励仍有明显反复，不能判定稳定收敛")
    axes[0].legend(loc="lower right", fontsize=10)
    axes[1].plot(steps[window - 1:] / 10000, success_mean, color="#0072B2",
                 linewidth=2, label="训练最近100局成功比例")
    axes[1].plot(evaluation_steps / 10000, evaluation_success, color="#B24700",
                 marker="D", linestyle="--", linewidth=1.5,
                 label="阶段评估成功率（每次10局）")
    axes[1].annotate("60万步：8/10", xy=(60, 80), xytext=(49, 94),
                     arrowprops={"arrowstyle": "->", "color": "#333333"})
    axes[1].annotate("70万步：0/10", xy=(70, 0), xytext=(73, 24),
                     arrowprops={"arrowstyle": "->", "color": "#333333"})
    axes[1].set(xlabel="累计环境步数（万步）", ylabel="成功率（%）", ylim=(-4, 104),
                 xlim=(0, 101), xticks=np.arange(0, 101, 10))
    axes[1].legend(loc="upper left", fontsize=10)
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.suptitle("PiPER Push：100万步训练记录\n"
                    "单次训练 seed=42；评估使用相同10个动作采样种子，初始场景固定", fontsize=14)
    output = directory / "directional_training_convergence.png"
    figure.savefig(output, dpi=160, facecolor="white")
    plt.close(figure)

manifest = {
    "sources": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (csv_path, evaluation_path)},
    "script": Path(__file__).name,
    "training_episodes": len(rows),
    "last_completed_episode_step": int(steps[-1]),
    "transformations": ["show all completed training episodes without filtering",
                        "trailing arithmetic mean over 100 episodes; no partial windows",
                        "evaluation checkpoints connected by dashed lines as visual guides"],
    "error_bars": "standard deviation of 10 action-sampling episodes; not confidence intervals",
    "replication": "one training seed; same 10 evaluation seeds across checkpoints; fixed reset",
    "interpretation": "reward improves early and in the last 50k steps, but evaluation regresses; stable convergence unverified",
    "output": output.name,
}
output.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(output)

# 本文件主要代码由 AI 助手完成。
