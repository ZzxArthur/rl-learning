"""CPU factorial reward experiment using a frozen copy of the learner's SAC."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "snapshot/twice_step/piper_push"
sys.path.insert(0, str(PROJECT))
CONFIG = json.loads((ROOT / "experiment_config.json").read_text())


def reward_components(env, action, info):
    import numpy as np

    block = env.data.body("push_block").xpos
    hand = env.data.site("push_point").xpos
    rotation = env.data.body("push_block").xmat.reshape(3, 3)
    distance = float(np.linalg.norm(block[:2] - env.goal_position[:2]))
    return {
        "hand": -float(np.linalg.norm(block - hand)),
        "goal": -5 * distance,
        "action": -0.01 * float(np.mean(action ** 2)),
        "height": -env.kz * abs(float(block[2] - env.goal_position[2])),
        "tilt": -env.kt * (1 - float(rotation[2, 2])),
        "brake": -float(np.clip(1 - distance / 0.04, 0, 1)) * (
            env.kv * float(np.linalg.norm(env.data.qvel[8:11]) ** 2)
            + env.kw * float(np.linalg.norm(env.data.qvel[11:14]) ** 2)
        ),
        "force": info["reward_force"],
        "success": float(env.success_steps > 0),
    }


def evaluate(actor, mode, seed):
    import numpy as np
    import torch
    from env import PiperPushEnv

    env = PiperPushEnv()
    observation, _ = env.reset(seed=seed)
    torch.manual_seed(seed)
    initial = env.data.body("push_block").xpos.copy()
    initial_error = float(np.linalg.norm(initial[:2] - env.goal_position[:2])) * 1000
    best_error = initial_error
    max_displacement = 0.0
    contacts = 0
    peak_force = 0.0
    total_reward = 0.0
    sums = {}
    with torch.inference_mode():
        for step in range(env.max_steps):
            state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            if mode == "mean":
                mean, _ = actor(state)
                action = torch.tanh(mean).squeeze(0).numpy()
            else:
                action = actor.sample(state)[0].squeeze(0).numpy()
            observation, reward, terminated, truncated, info = env.step(action)
            terms = reward_components(env, action, info)
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + value
            total_reward += reward
            block = env.data.body("push_block").xpos
            error = float(np.linalg.norm(block[:2] - env.goal_position[:2])) * 1000
            best_error = min(best_error, error)
            max_displacement = max(max_displacement, float(np.linalg.norm(block[:2] - initial[:2])) * 1000)
            contacts += info["push_force_peak_N"] > 1e-8
            peak_force = max(peak_force, info["push_force_peak_N"])
            if terminated or truncated:
                break
    result = {
        "mode": mode, "action_seed": seed, "steps": step + 1,
        "initial_error_mm": initial_error, "min_goal_error_mm": best_error,
        "final_goal_error_mm": error, "final_progress_mm": initial_error - error,
        "max_positive_progress_mm": initial_error - best_error,
        "max_displacement_mm": max_displacement, "contact_steps": contacts,
        "peak_force_N": peak_force,
        "success": bool(env.success_steps >= env.success_hold_steps),
        "terminated": bool(terminated), "truncated": bool(truncated),
        "final_linear_speed_m_s": float(np.linalg.norm(env.data.qvel[8:11])),
        "final_angular_speed_rad_s": float(np.linalg.norm(env.data.qvel[11:14])),
        "final_upright_cosine": float(env.data.body("push_block").xmat.reshape(3, 3)[2, 2]),
        "common_full_reward": total_reward, "common_full_reward_components": sums,
    }
    env.close()
    return result


def train_one(variant, seed):
    import numpy as np
    import torch
    from env import PiperPushEnv

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    condition = next(item for item in CONFIG["combinations"] if item["name"] == variant)
    if seed not in CONFIG["training_seeds"]:
        raise ValueError("Seed is not part of the declared experiment")
    folder = ROOT / "runs" / variant / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        print("Already complete", variant, seed, flush=True)
        return
    started = time.monotonic()
    history = []

    class ExperimentEnv(PiperPushEnv):
        def __init__(self):
            super().__init__()
            if not condition["flat"]:
                self.kz = self.kt = 0.0
            if not condition["brake"]:
                self.kv = self.kw = 0.0
            if not condition["force"]:
                self.kf = 0.0
            self.experiment_steps = 0
            self.contact_steps = 0
            self.best_goal_error_mm = 80.0
            self.component_totals = {}

        def step(self, action):
            observation, reward, terminated, truncated, info = super().step(action)
            terms = reward_components(self, action, info)
            for key, value in terms.items():
                self.component_totals[key] = self.component_totals.get(key, 0.0) + value
            self.contact_steps += info["push_force_peak_N"] > 1e-8
            self.experiment_steps += 1
            error = float(np.linalg.norm(self.data.body("push_block").xpos[:2] - self.goal_position[:2])) * 1000
            self.best_goal_error_mm = min(self.best_goal_error_mm, error)
            if self.experiment_steps % 1000 == 0:
                progress = {
                    "variant": variant, "seed": seed, "step": self.experiment_steps,
                    "elapsed_s": time.monotonic() - started,
                    "contact_steps": self.contact_steps,
                    "best_goal_error_mm": self.best_goal_error_mm,
                    "reward_components": self.component_totals,
                }
                (folder / "progress.json").write_text(json.dumps(progress, indent=2))
            return observation, reward, terminated, truncated, info

    def record_checkpoint(actor, step, alpha, env):
        assert next(actor.parameters()).device.type == "cpu"
        rng_state = torch.get_rng_state()
        numpy_state = np.random.get_state()
        was_training = actor.training
        actor.eval()
        mean_result = evaluate(actor, "mean", 100)
        sample_results = ([evaluate(actor, "sample", value) for value in CONFIG["sample_eval_seeds"]]
                          if step == CONFIG["total_env_steps"] else [])
        torch.set_rng_state(rng_state)
        np.random.set_state(numpy_state)
        actor.train(was_training)
        checkpoint_path = folder / f"checkpoint_{step:06d}.pt"
        torch.save({
            "model_state_dict": actor.state_dict(), "env_id": "PiperPushEnv",
            "state_dimension": 42, "action_dimension": 6,
            "training_seed": seed, "total_env_steps": step,
            "reward_condition": condition, "reward_coefficients": {
                key: getattr(env, key) for key in ("kz", "kt", "kv", "kw", "fmax", "kf")
            }, "alpha": float(alpha), "device": "cpu",
        }, checkpoint_path)
        entry = {"step": step, "mean": mean_result, "sample": sample_results}
        history.append(entry)
        (folder / "evaluation_history.json").write_text(json.dumps(history, indent=2))
        print("CHECKPOINT", variant, seed, step, json.dumps(mean_result), flush=True)
        if step == CONFIG["total_env_steps"]:
            shutil.copy2(checkpoint_path, folder / "final.pt")

    source = (PROJECT / "train.py").read_text().split("checkpoint_path =", 1)[0]
    assert source.count("seed = 42") == 1 and source.count("env = PiperPushEnv()") == 1
    assert source.count("env.close()") == 1
    source = source.replace("seed = 42", f"seed = {seed}", 1)
    source = source.replace("env = PiperPushEnv()", "env = make_env()", 1)
    source = source.replace("env.close()", "    if step % 10000 == 0:\n        record_checkpoint(actor, step, alpha, env)\nenv.close()", 1)
    namespace = {"make_env": ExperimentEnv, "record_checkpoint": record_checkpoint,
                 "__name__": "controlled_experiment", "__file__": str(PROJECT / "train.py")}
    exec(compile(source, str(PROJECT / "train.py"), "exec"), namespace)
    env = namespace["env"]
    final = {
        "variant": variant, "condition": condition, "seed": seed,
        "total_env_steps": namespace["num_steps"], "total_updates": namespace["update_count"],
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "elapsed_s": time.monotonic() - started, "final_alpha": float(namespace["alpha"]),
        "training_contact_steps": env.contact_steps,
        "training_best_goal_error_mm": env.best_goal_error_mm,
        "training_reward_components": env.component_totals,
        "training_episode_rewards": namespace["episode_rewards"],
        "evaluation_history": history,
    }
    (folder / "result.json").write_text(json.dumps(final, indent=2))
    print("COMPLETED", variant, seed, flush=True)


def run_suite(workers):
    def launch(variant, seed):
        folder = ROOT / "runs" / variant / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "result.json").exists():
            return variant, seed, 0
        with (folder / "train.log").open("w") as log:
            process = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--variant", variant, "--seed", str(seed)],
                cwd=folder, stdout=log, stderr=subprocess.STDOUT,
            )
        return variant, seed, process.returncode

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(launch, item["name"], seed)
                for seed in CONFIG["training_seeds"] for item in CONFIG["combinations"]]
        for job in as_completed(jobs):
            result = job.result()
            print("FINISHED", *result, flush=True)
            if result[2] != 0:
                failures.append(result)
    if failures:
        raise RuntimeError(f"Failed runs: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=[item["name"] for item in CONFIG["combinations"]])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=CONFIG["workers"])
    args = parser.parse_args()
    if args.variant is not None:
        if args.seed is None:
            parser.error("--variant requires --seed")
        train_one(args.variant, args.seed)
    else:
        run_suite(args.workers)


# 本文件主要代码由 AI 助手完成。
