"""Summarize the complete 8 x 3 CPU reward ablation at the training-seed level."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FACTORS = ("flat", "brake", "force")
SEED_COLORS = ("#0072B2", "#D55E00", "#009E73")
SEED_MARKERS = ("o", "s", "^")
SEED_LINES = ("-", "--", ":")
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "savefig.facecolor": "white",
}


def describe(values):
    values = np.asarray(values, dtype=float)
    return {
        "n_training_seeds": len(values),
        "mean": float(values.mean()),
        "sd_across_training_seeds": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
        "values_in_training_seed_order": values.tolist(),
    }


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_results(root, config):
    seeds = config["training_seeds"]
    variants = config["combinations"]
    if len(seeds) != 3 or len(set(seeds)) != 3 or len(variants) != 8:
        raise ValueError("This summary expects eight reward combinations and three unique training seeds.")
    conditions = [tuple(item[factor] for factor in FACTORS) for item in variants]
    if set(conditions) != set(itertools.product((False, True), repeat=3)):
        raise ValueError("The declared combinations must form the complete 2 x 2 x 2 factorial design.")
    paths = {
        (item["name"], seed): root / "runs" / item["name"] / f"seed_{seed}" / "result.json"
        for item in variants for seed in seeds
    }
    missing = [str(path.relative_to(root)) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Experiment is incomplete. Missing {len(missing)}/{len(paths)} final results:\n"
            + "\n".join(missing)
        )

    runs = {}
    provenance = []
    stages = config["checkpoint_steps"]
    sample_seeds = config["sample_eval_seeds"]
    for key, path in paths.items():
        variant, seed = key
        raw = path.read_bytes()
        run = json.loads(raw)
        if run["variant"] != variant or run["seed"] != seed:
            raise ValueError(f"Run identity does not match its path: {path}")
        if run["device"] != "cpu" or run["torch_threads"] != config["torch_threads_per_run"]:
            raise ValueError(f"CPU execution contract does not match the configuration: {path}")
        if run["total_env_steps"] != config["total_env_steps"]:
            raise ValueError(f"Training budget is incomplete or inconsistent: {path}")
        declared = next(item for item in variants if item["name"] == variant)
        if any(run["condition"][factor] != declared[factor] for factor in FACTORS):
            raise ValueError(f"Reward condition does not match the configuration: {path}")
        history = run["evaluation_history"]
        if [entry["step"] for entry in history] != stages:
            raise ValueError(f"Checkpoint evaluations are missing, duplicated, or out of order: {path}")
        if stages[-1] != run["total_env_steps"]:
            raise ValueError("The last checkpoint must match the final training budget.")
        final = history[-1]
        observed_sample_seeds = [entry["action_seed"] for entry in final["sample"]]
        if observed_sample_seeds != sample_seeds:
            raise ValueError(f"Final stochastic evaluation seeds do not match the protocol: {path}")
        numbers = [entry["mean"]["final_goal_error_mm"] for entry in history]
        numbers.extend(entry["final_goal_error_mm"] for entry in final["sample"])
        numbers.extend(final["mean"][metric] for metric in (
            "min_goal_error_mm", "contact_steps", "final_progress_mm",
            "max_positive_progress_mm", "max_displacement_mm", "peak_force_N",
        ))
        if not np.isfinite(numbers).all():
            raise ValueError(f"Non-finite evaluation metric in {path}")
        runs[key] = run
        provenance.append({
            "path": str(path.relative_to(root)),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    if len({run["total_updates"] for run in runs.values()}) != 1:
        raise ValueError("Update budgets differ between runs.")
    return runs, provenance


def factorial_effects(config, errors):
    seeds = config["training_seeds"]
    variant_by_condition = {
        tuple(item[factor] for factor in FACTORS): item["name"]
        for item in config["combinations"]
    }
    effects = {"main": {}, "interaction": {}}
    rows = []
    definitions = [("main", (factor,)) for factor in FACTORS]
    definitions.extend(("interaction", pair) for pair in itertools.combinations(FACTORS, 2))
    for kind, factors in definitions:
        name = "_".join(factors)
        context_factors = [factor for factor in FACTORS if factor not in factors]
        per_seed = []
        for seed in seeds:
            contexts = []
            for values in itertools.product((False, True), repeat=len(context_factors)):
                context = dict(zip(context_factors, values))
                observed = {}
                variants = {}
                for switches in itertools.product((False, True), repeat=len(factors)):
                    condition = context | dict(zip(factors, switches))
                    variant = variant_by_condition[tuple(condition[factor] for factor in FACTORS)]
                    observed[switches] = errors[(variant, seed)]
                    variants[switches] = variant
                if kind == "main":
                    difference = observed[(True,)] - observed[(False,)]
                    detail = {
                        "enabled_variant": variants[(True,)],
                        "disabled_variant": variants[(False,)],
                        "error_enabled_mm": observed[(True,)],
                        "error_disabled_mm": observed[(False,)],
                    }
                else:
                    difference = (observed[(True, True)] - observed[(True, False)]
                                  - observed[(False, True)] + observed[(False, False)])
                    detail = {
                        "error_00_mm": observed[(False, False)],
                        "error_10_mm": observed[(True, False)],
                        "error_01_mm": observed[(False, True)],
                        "error_11_mm": observed[(True, True)],
                    }
                contexts.append({"context": context, "difference_mm": difference, **detail})
                rows.append({
                    "effect_type": kind, "factors": name, "aggregation": "context",
                    "training_seed": seed, "context": json.dumps(context, sort_keys=True),
                    "difference_mm": difference, "n_training_seeds": 1, **detail,
                })
            seed_effect = float(np.mean([entry["difference_mm"] for entry in contexts]))
            per_seed.append({"training_seed": seed, "effect_mm": seed_effect, "contexts": contexts})
            rows.append({
                "effect_type": kind, "factors": name, "aggregation": "within_seed_mean",
                "training_seed": seed, "difference_mm": seed_effect,
                "n_training_seeds": 1,
            })
        values = [entry["effect_mm"] for entry in per_seed]
        across_seeds = describe(values)
        effects[kind][name] = {
            "factors": list(factors), "per_training_seed": per_seed,
            "across_training_seeds": across_seeds,
            "effect_sign_counts": {
                "positive": sum(value > 0 for value in values),
                "negative": sum(value < 0 for value in values),
                "zero": sum(value == 0 for value in values),
            },
        }
        rows.append({
            "effect_type": kind, "factors": name, "aggregation": "across_seed_mean",
            "difference_mm": across_seeds["mean"], "n_training_seeds": len(seeds),
            "sd_across_training_seeds_mm": across_seeds["sd_across_training_seeds"],
        })
    return effects, rows


def plot_summary(root, config, groups, effects):
    seeds = config["training_seeds"]
    names = [item["name"] for item in config["combinations"]]
    offsets = (-0.13, 0.0, 0.13)
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.5, 1]})
        ax = axes[0]
        for index, name in enumerate(names):
            values = groups[name]["deterministic"]["final_goal_error_mm"]
            for column, seed in enumerate(seeds):
                ax.scatter(values["values_in_training_seed_order"][column], index + offsets[column],
                           color=SEED_COLORS[column], marker=SEED_MARKERS[column], s=42,
                           label=f"Training seed {seed}" if index == 0 else None, zorder=3)
            ax.scatter(values["mean"], index, color="black", marker="D", s=52,
                       label="Mean of 3 training seeds" if index == 0 else None, zorder=4)
        ax.axvline(80, color="0.45", linestyle="--", linewidth=1.2, label="Initial error (80 mm)")
        ax.set(yticks=range(len(names)), yticklabels=[name.replace("_", " + ") for name in names],
               xlabel="Final XY goal error (mm)", title="Final deterministic evaluation")
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.grid(axis="x", color="0.9")

        ax = axes[1]
        for index, factor in enumerate(FACTORS):
            values = effects["main"][factor]["across_training_seeds"]
            for column in range(len(seeds)):
                ax.scatter(values["values_in_training_seed_order"][column], index + offsets[column],
                           color=SEED_COLORS[column], marker=SEED_MARKERS[column], s=42, zorder=3)
            ax.scatter(values["mean"], index, color="black", marker="D", s=52, zorder=4)
        ax.axvline(0, color="0.35", linestyle="--", linewidth=1.2)
        ax.set(yticks=range(len(FACTORS)), yticklabels=[name.title() for name in FACTORS],
               xlabel="Enabled - disabled error (mm)",
               title="Paired main effects\nPositive = larger error")
        ax.invert_yaxis()
        ax.grid(axis="x", color="0.9")
        fig.suptitle(f"Reward ablation at {config['total_env_steps']:,} environment steps\n"
                     "n = 3 independent training seeds per variant", fontsize=14)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.savefig(root / "summary.png", dpi=180, metadata={
            "Description": "Raw training-seed points and means for final deterministic XY error and paired main effects."
        })
        plt.close(fig)


def plot_learning_curves(root, config, groups):
    seeds = config["training_seeds"]
    steps = np.asarray(config["checkpoint_steps"]) / 1000
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.0), layout="constrained", sharex=True, sharey=True)
        for ax, item in zip(axes.flat, config["combinations"]):
            name = item["name"]
            curves = groups[name]["learning_curve"]["per_training_seed"]
            for column, seed in enumerate(seeds):
                ax.plot(steps, curves[column]["final_goal_error_mm"],
                        color=SEED_COLORS[column], marker=SEED_MARKERS[column],
                        linestyle=SEED_LINES[column], linewidth=1.2, markersize=4.5,
                        label=f"Training seed {seed}")
            ax.plot(steps, groups[name]["learning_curve"]["mean_final_goal_error_mm"],
                    color="black", marker="D", linewidth=2, markersize=4.5, label="Mean of 3 training seeds")
            ax.axhline(80, color="0.45", linestyle="--", linewidth=1, label="Initial error (80 mm)")
            ax.set(title=name.replace("_", " + "), xticks=steps)
            ax.grid(color="0.9")
        largest_error = max(
            80.0,
            max(value for group in groups.values()
                for curve in group["learning_curve"]["per_training_seed"]
                for value in curve["final_goal_error_mm"]),
        )
        axes.flat[0].set_ylim(0, largest_error * 1.06)
        for ax in axes[1]:
            ax.set_xlabel("Environment steps (thousands)", fontsize=9)
        fig.supylabel("Deterministic final XY goal error (mm)")
        fig.suptitle("Checkpoint evaluations without smoothing\nn = 3 training seeds per variant", fontsize=14)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.savefig(root / "learning_curves.png", dpi=180, metadata={
            "Description": "Eight panels show the three original training-seed checkpoint trajectories and their arithmetic mean."
        })
        plt.close(fig)


def summarize(root):
    root = Path(root).resolve()
    config_path = root / "experiment_config.json"
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    runs, provenance = load_results(root, config)
    seeds = config["training_seeds"]
    groups = {}
    rows = []
    errors = {}
    for condition in config["combinations"]:
        name = condition["name"]
        deterministic = []
        stochastic = []
        curves = []
        for seed in seeds:
            run = runs[(name, seed)]
            final = run["evaluation_history"][-1]
            deterministic.append(final["mean"])
            samples = final["sample"]
            sample_errors = np.asarray([entry["final_goal_error_mm"] for entry in samples])
            sample_success_count = sum(entry["success"] for entry in samples)
            model_stochastic = {
                "training_seed": seed, "num_action_seeds": len(samples),
                "action_seeds": [entry["action_seed"] for entry in samples],
                "mean_final_goal_error_mm": float(sample_errors.mean()),
                "sd_within_model_final_goal_error_mm": float(sample_errors.std(ddof=1)),
                "success_count": sample_success_count,
                "success_rate": sample_success_count / len(samples),
                "final_goal_errors_mm": sample_errors.tolist(),
                "successes": [bool(entry["success"]) for entry in samples],
            }
            stochastic.append(model_stochastic)
            curves.append({
                "training_seed": seed,
                "final_goal_error_mm": [entry["mean"]["final_goal_error_mm"] for entry in run["evaluation_history"]],
            })
            metric = final["mean"]
            errors[(name, seed)] = float(metric["final_goal_error_mm"])
            rows.append({
                "variant": name, "training_seed": seed,
                "total_env_steps": run["total_env_steps"], "total_updates": run["total_updates"],
                "final_goal_error_mm": metric["final_goal_error_mm"],
                "deterministic_success": int(metric["success"]),
                "contact_steps": metric["contact_steps"], "min_goal_error_mm": metric["min_goal_error_mm"],
                "final_progress_mm": metric["final_progress_mm"],
                "max_positive_progress_mm": metric["max_positive_progress_mm"],
                "max_displacement_mm": metric["max_displacement_mm"], "peak_force_N": metric["peak_force_N"],
                "common_full_reward": metric["common_full_reward"],
                "training_contact_steps": run["training_contact_steps"],
                "training_best_goal_error_mm": run["training_best_goal_error_mm"],
                "stochastic_num_action_seeds": len(samples),
                "stochastic_mean_final_goal_error_mm": model_stochastic["mean_final_goal_error_mm"],
                "stochastic_success_count": sample_success_count,
                "stochastic_success_rate": model_stochastic["success_rate"],
                "source_result": f"runs/{name}/seed_{seed}/result.json",
            })
        curve_values = np.asarray([entry["final_goal_error_mm"] for entry in curves])
        group = {
            "condition": condition, "training_seeds": seeds,
            "deterministic": {
                metric: describe([entry[metric] for entry in deterministic])
                for metric in ("final_goal_error_mm", "contact_steps", "min_goal_error_mm",
                               "final_progress_mm", "max_positive_progress_mm", "max_displacement_mm",
                               "peak_force_N", "common_full_reward")
            },
            "stochastic": {
                "per_trained_model": stochastic,
                "across_trained_models": {
                    "mean_final_goal_error_mm": describe([entry["mean_final_goal_error_mm"] for entry in stochastic]),
                    "success_rate": describe([entry["success_rate"] for entry in stochastic]),
                },
            },
            "learning_curve": {
                "checkpoint_steps": config["checkpoint_steps"], "per_training_seed": curves,
                "mean_final_goal_error_mm": curve_values.mean(axis=0).tolist(),
                "sd_across_training_seeds_mm": curve_values.std(axis=0, ddof=1).tolist(),
            },
        }
        success_count = sum(entry["success"] for entry in deterministic)
        group["deterministic"]["success"] = {
            "successful_model_count": success_count, "num_trained_models": len(seeds),
            "fraction": f"{success_count}/{len(seeds)}", "rate": success_count / len(seeds),
            "per_training_seed": [
                {"training_seed": seed, "success": bool(entry["success"])}
                for seed, entry in zip(seeds, deterministic)
            ],
        }
        groups[name] = group

    effects, effect_rows = factorial_effects(config, errors)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_directory": str(root), "configuration": config,
        "methodology": {
            "primary_metric": "Final-checkpoint deterministic final XY goal error in mm, lower is better.",
            "replication_unit": "Independently trained model identified by training_seed.",
            "num_training_seeds_per_variant": len(seeds), "num_variants": len(groups),
            "training_seed_order": seeds,
            "main_effect": "For each training seed, average Y(enabled)-Y(disabled) over the four settings of the other two factors. Then average the three seed-level effects.",
            "two_factor_interaction": "For each training seed, average Y11-Y10-Y01+Y00 over the two settings of the remaining factor. Then average the three seed-level contrasts.",
            "effect_sign": "Positive contrasts increase final XY error. Negative contrasts decrease it.",
            "spread": "Sample standard deviation across the three training-seed values (ddof=1). Figures show each seed and the arithmetic mean, without confidence intervals or significance tests.",
            "stochastic_aggregation": "First summarize the 20 common action seeds within each trained model. Then summarize the three model-level means and success rates with equal model weight.",
            "success": "Environment termination after ten consecutive stable in-goal steps. Each final deterministic model contributes one fixed-scene trial.",
            "checkpoint_curves": "Measured stage errors and arithmetic means are connected in chronological order without smoothing. All eight panels share axes and include the 80 mm initial-error reference.",
            "missing_data": "Every declared final result and checkpoint is required. No runs are excluded, imputed, or substituted.",
            "attribution": "Descriptive paired factorial contrasts for this configuration. The report does not select a unique cause of failure.",
        },
        "limitations": [
            "There are three independent training seeds per reward combination.",
            "The environment uses one fixed robot, block and goal initialization. Action seeds vary policy samples within that scene.",
            "Stochastic episodes from one model share learned weights and are nested observations. They do not increase the number of independently trained models.",
            "The main effects average over other reward factors. Context-level contrasts and interactions retain possible dependence on those factors.",
            "The scope is the declared 40000-step CPU configuration and frozen learner implementation.",
        ],
        "provenance": {
            "configuration_sha256": hashlib.sha256(config_raw).hexdigest(),
            "source_results": provenance,
            "plot_font": "DejaVu Sans", "plot_dpi": 180,
            "training_seed_colors": dict(zip(map(str, seeds), SEED_COLORS)),
            "figure_data": "results.csv, paired_effects.csv and the learning_curve fields in this file.",
        },
        "groups": groups, "effects": effects,
    }
    write_csv(root / "results.csv", rows, list(rows[0]))
    write_csv(root / "paired_effects.csv", effect_rows, [
        "effect_type", "factors", "aggregation", "training_seed", "context",
        "enabled_variant", "disabled_variant", "error_enabled_mm", "error_disabled_mm",
        "error_00_mm", "error_10_mm", "error_01_mm", "error_11_mm", "difference_mm",
        "n_training_seeds", "sd_across_training_seeds_mm",
    ])
    plot_summary(root, config, groups, effects)
    plot_learning_curves(root, config, groups)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Summarized {len(rows)} final runs with n={len(seeds)} training seeds per variant.")
    print(f"Outputs written to {root}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        summarize(args.experiment_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


# 本文件主要代码由 AI 助手完成。
