"""将逐物理步接触力画成逐局图，并按训练奖励阈值统计超阈时长。"""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


TERMINAL_WINDOW_S = 0.4
FORCES = (
    ("table_force_N", "table", "机械臂碰桌载荷", "#0072B2",
     "table_force_free_N", "table_force_scale_N", 1.0, 20.0),
    ("block_down_force_N", "block_down", "机械臂向下压块力", "#007D60",
     "block_down_force_free_N", "block_down_force_scale_N", 0.5, 5.0),
)
SIDES = {"right": "右", "left": "左", "up": "上", "down": "下", "fixed": "固定"}


def summarize(evaluation):
    """校验入口数据一次，保留每个物理步，不平滑、不剔除峰值。"""
    config = evaluation["reward_config"]
    thresholds = {
        prefix: {"onset_N": float(config.get(free_key, free_default)),
                 "saturation_N": float(config.get(free_key, free_default)
                                       + config.get(scale_key, scale_default))}
        for _, prefix, _, _, free_key, scale_key, free_default, scale_default in FORCES
    }
    episodes = []
    for record in evaluation["episodes"]:
        trace = record.get("force_trace", [])
        if len(trace) < 2:
            raise ValueError(f"第 {record['episode']} 局缺少逐物理步 force_trace；请先记录接触力")
        values = np.array([[sample[key] for key in
                            ("time_s", "push_force_N", "table_force_N", "block_down_force_N")]
                           for sample in trace], dtype=float)
        if not np.isfinite(values).all() or np.any(values[:, 1:] < -1e-9):
            raise ValueError(f"第 {record['episode']} 局接触载荷须为非负有限值")
        times = values[:, 0]
        if times[0] <= 0 or np.any(np.diff(times) <= 0):
            raise ValueError("time_s 须为从首个物理步开始、严格递增的真实仿真时间")
        dt = float(np.median(np.diff(times)))
        intervals = np.diff(times, prepend=max(0.0, times[0] - dt))
        terminal = times > max(0.0, times[-1] - TERMINAL_WINDOW_S) + 1e-9
        control = record.get("control_trace", [])
        summary = {
            "episode": int(record["episode"]), "seed": int(record["seed"]),
            "block_side": record.get("block_side", "fixed"),
            "success": bool(record.get("success", False)),
            "duration_s": float(times[-1]), "physics_samples": len(times),
            "physics_dt_median_s": dt,
            "terminal_window_s": float(intervals[terminal].sum()),
            "push_peak_N": float(values[:, 1].max()),
            "push_mean_N": float(values[:, 1].mean()),
            "final_joint_tracking_error_rad": control[-1].get("joint_tracking_error_rad") if control else None,
            "final_actuator_torque_norm_Nm": control[-1].get("actuator_torque_norm_Nm") if control else None,
        }
        for column, (_, prefix, _, _, _, _, _, _) in enumerate(FORCES, start=2):
            load = values[:, column]
            onset = thresholds[prefix]["onset_N"]
            above = load > onset + 1e-9
            longest = running = 0.0
            for exceeds, duration in zip(above, intervals):
                running = running + float(duration) if exceeds else 0.0
                longest = max(longest, running)
            summary.update({
                f"{prefix}_threshold_N": onset,
                f"{prefix}_saturation_N": thresholds[prefix]["saturation_N"],
                f"{prefix}_peak_N": float(load.max()),
                f"{prefix}_mean_N": float(load.mean()),
                f"{prefix}_above_threshold_pct": float(100 * above.mean()),
                f"{prefix}_above_threshold_duration_s": float(intervals[above].sum()),
                f"{prefix}_longest_above_threshold_s": longest,
                f"{prefix}_terminal_mean_N": float(load[terminal].mean()),
                f"{prefix}_terminal_peak_N": float(load[terminal].max()),
                f"{prefix}_terminal_above_threshold_pct": float(100 * above[terminal].mean()),
                f"{prefix}_terminal_above_threshold_s": float(intervals[terminal & above].sum()),
            })
        episodes.append({"times": times, "values": values, "summary": summary})
    if not episodes:
        raise ValueError("评估记录中没有回合")
    return episodes, thresholds


def draw_axis(axis, episode, column, thresholds, ylim, xmax):
    _, prefix, label, color, *_ = FORCES[column]
    times, values, summary = episode["times"], episode["values"], episode["summary"]
    load = values[:, column + 2]
    onset, saturation = thresholds[prefix]["onset_N"], thresholds[prefix]["saturation_N"]
    axis.axvspan(max(0.0, times[-1] - TERMINAL_WINDOW_S), times[-1],
                 color="#777777", alpha=.14, linewidth=0)
    axis.plot(times, load, color=color, linewidth=.85)
    axis.fill_between(times, onset, load, where=load > onset + 1e-9,
                      color="#D55E00", alpha=.22, linewidth=0)
    axis.axhline(onset, color="#9D4300", linestyle="--", linewidth=1.1)
    axis.axhline(saturation, color="#8E3087", linestyle="-.", linewidth=1.0)
    axis.set(xlim=(0, xmax), ylim=(0, ylim), ylabel=f"{label}（N）", xlabel="仿真时间（秒）")
    axis.grid(alpha=.20)
    side = SIDES.get(summary["block_side"], summary["block_side"])
    axis.set_title(
        f"第 {summary['episode']} 局 · {side}侧 · seed {summary['seed']}\n"
        f"峰值 {summary[f'{prefix}_peak_N']:.2f} N；"
        f"末 0.4 s 均值 {summary[f'{prefix}_terminal_mean_N']:.2f} N；"
        f"全程超阈 {summary[f'{prefix}_above_threshold_pct']:.1f}%",
        fontsize=10, loc="left",
    )


def plot_forces(evaluation_path, output_dir):
    evaluation_path = Path(evaluation_path).resolve()
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    episodes, thresholds = summarize(evaluation)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    limits = [1.08 * max(thresholds[prefix]["saturation_N"],
                        *(episode["summary"][f"{prefix}_peak_N"] for episode in episodes), 1e-6)
              for _, prefix, *_ in FORCES]
    xmax = max(episode["times"][-1] for episode in episodes)
    legend_handles = [
        Line2D([], [], color="#333333", linewidth=1, label="原始逐物理步载荷（未平滑）"),
        Line2D([], [], color="#9D4300", linestyle="--", label="开始惩罚阈值"),
        Line2D([], [], color="#8E3087", linestyle="-.", label="惩罚封顶点"),
        Patch(facecolor="#777777", alpha=.14, label="最后 0.4 秒"),
    ]
    style = {"font.family": "Noto Sans CJK SC", "font.size": 10,
             "axes.unicode_minus": False, "figure.facecolor": "white",
             "axes.spines.top": False, "axes.spines.right": False}
    outputs = []
    with plt.rc_context(style):
        for start in range(0, len(episodes), 5):
            chunk = episodes[start:start + 5]
            fig, axes = plt.subplots(len(chunk), 2, figsize=(14, 3.0 * len(chunk) + 1.0),
                                      squeeze=False, layout="constrained")
            for row, episode in enumerate(chunk):
                for column in range(2):
                    draw_axis(axes[row, column], episode, column, thresholds, limits[column], xmax)
            fig.suptitle(
                f"PiPER Push 逐局接触力：第 {chunk[0]['summary']['episode']}–{chunk[-1]['summary']['episode']} 局\n"
                "虚线为训练奖励阈值，不是官方物理安全限值；同列坐标尺度相同，保留全部峰值",
                fontsize=13,
            )
            fig.legend(handles=legend_handles, loc="outside lower center", ncol=4, fontsize=9)
            name = f"force_overview_{chunk[0]['summary']['episode']:02d}_{chunk[-1]['summary']['episode']:02d}.png"
            fig.savefig(output_dir / name, dpi=170, facecolor="white")
            plt.close(fig)
            outputs.append(name)
        for episode in episodes:
            fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
            for column in range(2):
                draw_axis(axes[column], episode, column, thresholds, limits[column], episode["times"][-1])
            fig.suptitle("PiPER Push：逐物理步接触力（N）\n"
                          "超阈区域填色；奖励阈值不代表官方安全限值；纵轴与其他局共用尺度", fontsize=13)
            fig.legend(handles=legend_handles, loc="outside lower center", ncol=4, fontsize=9)
            name = f"force_episode_{episode['summary']['episode']:02d}.png"
            fig.savefig(output_dir / name, dpi=170, facecolor="white")
            plt.close(fig)
            outputs.append(name)
    rows = [episode["summary"] for episode in episodes]
    with (output_dir / "force_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "source_evaluation": str(evaluation_path),
        "source_sha256": hashlib.sha256(evaluation_path.read_bytes()).hexdigest(),
        "checkpoint": evaluation["checkpoint"], "action_mode": evaluation.get("action_mode"),
        "threshold_kind": "training reward onset and cost saturation, not official safety limits",
        "thresholds": thresholds, "terminal_window_requested_s": TERMINAL_WINDOW_S,
        "force_unit": "N", "time_unit": "s", "smoothing": "none",
        "aggregation": {
            "peak_mean": "all recorded physical substeps; equal sample weight",
            "above_threshold_pct": "100 * count(force > onset + 1e-9) / sample_count",
            "durations": "sum of physical sample intervals whose force exceeds onset + 1e-9",
            "terminal": "samples with time_s > episode_end - 0.4 s; excludes left boundary",
            "longest_above_threshold_s": "longest consecutive sum of above-threshold sample intervals",
            "bounds": "all episodes share each force type's 0-based vertical scale; no clipped peaks",
        },
        "force_definitions": {
            "table": "sum of norms at robot-table contacts, excluding block-table support",
            "block_down": "sum of positive world-down components of robot forces on block",
        },
        "episodes": rows, "figure_files": outputs,
    }
    (output_dir / "force_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    options = "".join(f'<option value="force_episode_{row["episode"]:02d}.png">第 {row["episode"]} 局 · '
                      f'{html.escape(row["block_side"])} · seed {row["seed"]}</option>' for row in rows)
    table_rows = []
    for row in rows:
        table_rows.append(
            f'<tr><td><a href="force_episode_{row["episode"]:02d}.png">{row["episode"]}</a></td>'
            f'<td>{html.escape(row["block_side"])}</td><td>{row["seed"]}</td>'
            f'<td>{row["table_peak_N"]:.2f}</td><td>{row["table_above_threshold_pct"]:.1f}%</td>'
            f'<td>{row["block_down_peak_N"]:.2f}</td><td>{row["block_down_above_threshold_pct"]:.1f}%</td>'
            f'<td>{row["block_down_terminal_mean_N"]:.2f}</td>'
            f'<td>{row["block_down_terminal_peak_N"]:.2f}</td>'
            f'<td>{row["block_down_terminal_above_threshold_pct"]:.1f}%</td></tr>'
        )
    overview_images = "".join(f'<a href="{name}"><img src="{name}" alt="逐局碰桌力与压块力原始曲线总览"></a>'
                              for name in outputs if "overview" in name)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PiPER Push 逐局力分析</title><style>
body{{font:16px system-ui,sans-serif;max-width:1450px;margin:24px auto;padding:0 20px;color:#172126;background:#fff}}
h1{{font-size:28px}} p{{line-height:1.6}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:9px;border-bottom:1px solid #ccd2d6;text-align:right}}th:first-child,td:first-child{{text-align:left}}
img{{display:block;width:100%;height:auto;margin:16px 0}} select{{padding:8px;font-size:16px}}a{{color:#075e8b}}
.note{{padding:12px 16px;background:#fff3df;border-left:4px solid #9d4300}}code{{overflow-wrap:anywhere}}
</style><h1>PiPER Push：每局是否超过奖励力阈值</h1>
<p class="note">碰桌载荷开始惩罚阈值 {thresholds['table']['onset_N']:g} N，封顶点 {thresholds['table']['saturation_N']:g} N；
向下压块力开始惩罚阈值 {thresholds['block_down']['onset_N']:g} N，封顶点 {thresholds['block_down']['saturation_N']:g} N。
这些是训练奖励参数，不是官方物理安全限值，也不是实际限力。全部曲线保留原始物理子步，未平滑或删峰。</p>
<p>来源：<code>{html.escape(str(evaluation_path))}</code><br>
权重：<code>{html.escape(str(evaluation['checkpoint']))}</code><br>
<a href="force_summary.csv">下载逐局指标 CSV</a> · <a href="force_summary.json">完整指标与数据来源</a></p>
<h2>逐局检查</h2><label for="episode">选择回合：</label><select id="episode" onchange="document.getElementById('detail').src=this.value">{options}</select>
<img id="detail" src="force_episode_{rows[0]['episode']:02d}.png" alt="所选回合的碰桌力与向下压块力；橙色填充为超阈，灰色为最后0.4秒">
<h2>逐局数值</h2><p>力单位均为 N。超阈比例按全部物理采样点计算；最后0.4秒用于检查结束前是否持续压块。</p>
<table><thead><tr><th>局</th><th>方块侧</th><th>种子</th><th>碰桌峰值</th><th>碰桌超阈</th>
<th>下压峰值</th><th>下压超阈</th><th>末0.4秒下压均值</th><th>末0.4秒下压峰值</th><th>末0.4秒超阈</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table><h2>全部回合总览</h2>{overview_images}
<p><a href="README.md">本轮诊断与复现说明</a>。制图过程参考 Scientific Agent Skills 的 scientific-visualization：
Kassis, T., Agarwal, V., He, Y., Patel, D., &amp; Brueckner, A. M. (2026).
<a href="https://doi.org/10.48550/arXiv.2609.00065">Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents</a>。
数值结论来自本地仿真记录，不来自该文献。</p>
</html>'''
    (output_dir / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps({"episodes": len(rows), "table_episodes_above": sum(row["table_above_threshold_pct"] > 0 for row in rows),
                      "down_episodes_above": sum(row["block_down_above_threshold_pct"] > 0 for row in rows),
                      "terminal_down_episodes_above": sum(row["block_down_terminal_above_threshold_pct"] > 0 for row in rows),
                      "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot_forces(args.evaluation, args.output_dir)


# 本文件主要代码由 AI 助手完成。
