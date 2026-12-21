"""Train PPO from scratch using Stable-Baselines3 and eight parallel environments."""

import argparse
import csv
import os
import time
import multiprocessing as mp
from collections import deque

import numpy as np
import torch
from torch import nn
from gymnasium import Wrapper
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from car_env import CarEnv


N_ENVS = 8


class WorkerThreadWrapper(Wrapper):
    """Keep each SubprocVecEnv worker's PyTorch thread pool to one thread."""

    def __init__(self, env):
        torch.set_num_threads(1)
        super().__init__(env)


def evaluate_model(model, seeds):
    """Evaluate deterministically on fixed seeds; evaluation steps are not training steps."""
    env = CarEnv()
    rewards = []
    for seed in seeds:
        observation, _ = env.reset(seed=int(seed))
        total = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += reward
        rewards.append(total)
    env.close()
    return float(np.mean(rewards))


def copy_es_actor_weights(model, checkpoint_path):
    """Copy the ES MLP weights into the matching PPO actor layers."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    actor_layers = model.policy.mlp_extractor.policy_net

    pairs = [
        (actor_layers[0], "layers.0"),
        (actor_layers[2], "layers.2"),
        (model.policy.action_net, "layers.4"),
    ]
    with torch.no_grad():
        for layer, prefix in pairs:
            layer.weight.copy_(state[f"{prefix}.weight"])
            layer.bias.copy_(state[f"{prefix}.bias"])


def load_es_reward(checkpoint_path, seeds):
    """Calculate the ES policy's reference reward for the transfer sanity check."""
    from policy import load_policy, numpy_forward

    _, flat, _ = load_policy(checkpoint_path)
    env = CarEnv()
    rewards = []
    for seed in seeds:
        observation, _ = env.reset(seed=int(seed))
        total = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            observation, reward, terminated, truncated, _ = env.step(numpy_forward(flat, observation))
            total += reward
        rewards.append(total)
    env.close()
    return float(np.mean(rewards))


class EvaluationCallback(BaseCallback):
    """Log deterministic evaluation reward against actual environment timesteps."""

    def __init__(self, eval_seeds, eval_freq, initial_reward, started_at, verbose=0):
        super().__init__(verbose)
        self.eval_seeds = list(eval_seeds)
        self.eval_freq = int(eval_freq)
        self.started_at = started_at
        self.next_eval = self.eval_freq
        self.records = [{
            "env_steps": 0,
            "eval_reward": round(float(initial_reward), 4),
            "rolling_episode_reward": "",
            "elapsed_seconds": round(time.perf_counter() - started_at, 3),
        }]
        self.recent_episode_rewards = deque(maxlen=20)

    def _on_step(self):
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for info, done in zip(infos, dones):
            if done and "episode" in info:
                self.recent_episode_rewards.append(float(info["episode"]["r"]))

        if self.num_timesteps >= self.next_eval:
            reward = evaluate_model(self.model, self.eval_seeds)
            rolling = (
                float(np.mean(self.recent_episode_rewards))
                if self.recent_episode_rewards else ""
            )
            self.records.append({
                "env_steps": self.num_timesteps,
                "eval_reward": round(reward, 4),
                "rolling_episode_reward": round(rolling, 4) if rolling != "" else "",
                "elapsed_seconds": round(time.perf_counter() - self.started_at, 3),
            })
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.eval_freq
            print(f"  PPO step {self.num_timesteps:>8,} | deterministic eval {reward:8.2f}")
        return True


def write_run_csv(path, algorithm, seed, records, train_time):
    columns = [
        "algorithm", "seed", "env_steps", "eval_reward",
        "rolling_episode_reward", "elapsed_seconds", "train_time_seconds",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({
                "algorithm": algorithm,
                "seed": seed,
                **record,
                "train_time_seconds": round(train_time, 3),
            })


def combine_run_csvs(output_dir, algorithm, output_name):
    """Combine per-seed logs without mixing scratch and pretrained runs."""
    import glob

    pattern = os.path.join(output_dir, f"{algorithm}_seed_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        return
    with open(os.path.join(output_dir, output_name), "w", newline="", encoding="utf-8") as out_file:
        writer = None
        for path in files:
            with open(path, newline="", encoding="utf-8") as in_file:
                reader = csv.DictReader(in_file)
                if writer is None:
                    writer = csv.DictWriter(out_file, fieldnames=reader.fieldnames)
                    writer.writeheader()
                writer.writerows(reader)


def train_ppo_runs(
    seeds,
    total_timesteps=500_000,
    eval_freq=25_000,
    eval_seeds=None,
    output_dir="results",
    algorithm="ppo_scratch",
    pretrained_path=None,
):
    """Shared training loop used by scratch PPO and ES-pretrained PPO."""
    os.makedirs(output_dir, exist_ok=True)
    eval_seeds = list(eval_seeds if eval_seeds is not None else range(5000, 5010))
    all_summaries = []

    for seed in seeds:
        print(f"\n{algorithm}: seed {seed}, {total_timesteps:,} steps, {N_ENVS} environments")
        torch.set_num_threads(1)
        started = time.perf_counter()
        monitor_dir = os.path.join(output_dir, f"{algorithm}_monitor_seed_{seed}")
        os.makedirs(monitor_dir, exist_ok=True)

        # make_vec_env wraps every worker's CarEnv in SB3's Monitor wrapper.
        vector_env = make_vec_env(
            CarEnv,
            n_envs=N_ENVS,
            seed=int(seed),
            vec_env_cls=SubprocVecEnv,
            monitor_dir=monitor_dir,
            wrapper_class=WorkerThreadWrapper,
        )

        policy_kwargs = {
            "net_arch": dict(pi=[16, 16], vf=[64, 64]),
            "activation_fn": nn.Tanh,
        }
        if pretrained_path:
            policy_kwargs["log_std_init"] = -2.0

        model = PPO(
            "MlpPolicy",
            vector_env,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            seed=int(seed),
            device="cpu",
            policy_kwargs=policy_kwargs,
            verbose=1,
        )

        if pretrained_path:
            copy_es_actor_weights(model, pretrained_path)
            es_reward = load_es_reward(pretrained_path, eval_seeds)
            initial_reward = evaluate_model(model, eval_seeds)
            difference = abs(es_reward - initial_reward)
            print(
                f"  Transfer sanity check | ES {es_reward:.3f} | PPO before training "
                f"{initial_reward:.3f} | difference {difference:.6f}"
            )
        else:
            es_reward = ""
            difference = ""
            initial_reward = evaluate_model(model, eval_seeds)

        callback = EvaluationCallback(eval_seeds, eval_freq, initial_reward, started)
        model.learn(total_timesteps=int(total_timesteps), callback=callback, progress_bar=False)
        final_steps = int(model.num_timesteps)
        final_reward = evaluate_model(model, eval_seeds)
        if callback.records[-1]["env_steps"] != final_steps:
            callback.records.append({
                "env_steps": final_steps,
                "eval_reward": round(final_reward, 4),
                "rolling_episode_reward": "",
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            })

        train_time = time.perf_counter() - started
        model_path = os.path.join(output_dir, f"{algorithm}_seed_{seed}")
        model.save(model_path)
        vector_env.close()

        csv_path = os.path.join(output_dir, f"{algorithm}_seed_{seed}.csv")
        write_run_csv(csv_path, algorithm, seed, callback.records, train_time)
        summary = {
            "algorithm": algorithm,
            "seed": seed,
            "model_path": model_path + ".zip",
            "csv_path": csv_path,
            "training_steps": final_steps,
            "train_time_seconds": round(train_time, 3),
            "initial_eval_reward": round(initial_reward, 4),
            "final_eval_reward": round(final_reward, 4),
            "es_eval_reward": round(es_reward, 4) if es_reward != "" else "",
            "sanity_difference": round(difference, 6) if difference != "" else "",
        }
        all_summaries.append(summary)
        print(f"Saved {model_path}.zip | final eval {final_reward:.2f} | time {train_time:.1f}s")

    if algorithm == "ppo_scratch":
        combine_run_csvs(output_dir, algorithm, "ppo_results.csv")
        summary_path = os.path.join(output_dir, "ppo_scratch_summary.csv")
    else:
        combine_run_csvs(output_dir, algorithm, "pretrained_results.csv")
        summary_path = os.path.join(output_dir, "pretrained_summary.csv")

    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(all_summaries)
    return all_summaries


def main():
    parser = argparse.ArgumentParser(description="Train PPO from scratch.")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(range(5000, 5010)))
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    train_ppo_runs(
        seeds=args.seeds,
        total_timesteps=args.steps,
        eval_freq=args.eval_freq,
        eval_seeds=args.eval_seeds,
        output_dir=args.output,
        algorithm="ppo_scratch",
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
