"""Hand-written OpenAI-ES style training for the 2D car environment."""

import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from car_env import CarEnv
from policy import PolicyNetwork, flatten_weights, load_flat_weights, numpy_forward, save_policy


_WORKER_ENV = None


def _init_worker():
    """Create one environment per worker process."""
    global _WORKER_ENV
    torch.set_num_threads(1)
    _WORKER_ENV = CarEnv()


def _run_episode(env, weights, seed):
    observation, _ = env.reset(seed=int(seed))
    total_reward = 0.0
    steps = 0
    terminated = truncated = False

    while not (terminated or truncated):
        action = numpy_forward(weights, observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        steps += 1

    return total_reward, steps


def _score_candidate(job):
    """Score one candidate on the same fixed training seeds."""
    global _WORKER_ENV
    if _WORKER_ENV is None:
        _init_worker()
    weights, seeds = job
    rewards = []
    total_steps = 0
    for seed in seeds:
        reward, steps = _run_episode(_WORKER_ENV, weights, seed)
        rewards.append(reward)
        total_steps += steps
    return float(np.mean(rewards)), total_steps


def evaluate_weights(weights, seeds):
    """Deterministic evaluation; these steps are not part of the ES budget."""
    env = CarEnv()
    results = [_run_episode(env, weights, seed) for seed in seeds]
    env.close()
    return float(np.mean([item[0] for item in results]))


def rank_fitness(rewards):
    """Convert rewards into centred rank utilities in [-0.5, 0.5]."""
    order = np.argsort(np.argsort(rewards))
    if len(rewards) == 1:
        return np.zeros(1, dtype=np.float32)
    return (order / (len(rewards) - 1) - 0.5).astype(np.float32)


def write_csv(path, rows):
    columns = [
        "env_steps", "generation", "mean_candidate_reward", "best_candidate_reward",
        "best_reward_so_far", "eval_reward", "sigma", "elapsed_seconds",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Train the car policy with a hand-written Evolution Strategy.")
    parser.add_argument("--steps", type=int, default=500_000, help="Training environment-step budget.")
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[1000, 1001])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(range(5000, 5010)))
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    if args.population < 2 or args.workers < 1 or args.steps < 1:
        parser.error("population must be >= 2, workers and steps must be positive")

    os.makedirs(args.output, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Start from a small random neural policy, then evolve its full parameter vector.
    model = PolicyNetwork()
    theta = flatten_weights(model)
    best_weights = theta.copy()
    best_train_reward = -float("inf")
    sigma = float(args.sigma)
    cumulative_steps = 0
    rows = []
    started = time.perf_counter()

    initial_eval = evaluate_weights(best_weights, args.eval_seeds)
    rows.append({
        "env_steps": 0, "generation": 0, "mean_candidate_reward": "",
        "best_candidate_reward": "", "best_reward_so_far": "",
        "eval_reward": round(initial_eval, 4), "sigma": round(sigma, 5),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    })

    print(f"ES: target {args.steps:,} training steps | population {args.population} | {args.workers} workers")
    print("Evaluation episodes for the plotted curve use fixed seeds and are excluded from the step budget.")
    print(f"Initial deterministic evaluation: {initial_eval:.2f}")

    context = mp.get_context("spawn")
    pool = context.Pool(processes=args.workers, initializer=_init_worker)
    generation = 0
    try:
        while cumulative_steps < args.steps:
            generation += 1
            noise = rng.standard_normal((args.population, theta.size), dtype=np.float32)
            candidates = theta[None, :] + sigma * noise
            jobs = [(candidate, args.train_seeds) for candidate in candidates]
            scored = pool.map(_score_candidate, jobs)
            rewards = np.asarray([item[0] for item in scored], dtype=np.float32)
            generation_steps = sum(item[1] for item in scored)
            cumulative_steps += generation_steps

            utilities = rank_fitness(rewards)
            # Hand-written OpenAI-ES update: weighted noise direction.
            theta += (args.learning_rate / (args.population * sigma)) * (utilities @ noise)

            best_index = int(np.argmax(rewards))
            if rewards[best_index] > best_train_reward:
                best_train_reward = float(rewards[best_index])
                best_weights = candidates[best_index].copy()
                temp_model = PolicyNetwork()
                load_flat_weights(temp_model, best_weights)
                save_policy(
                    os.path.join(args.output, "best_es.pt"),
                    temp_model,
                    extra={"generation": generation, "best_train_reward": best_train_reward},
                )

            eval_reward = evaluate_weights(best_weights, args.eval_seeds)
            elapsed = time.perf_counter() - started
            row = {
                "env_steps": cumulative_steps,
                "generation": generation,
                "mean_candidate_reward": round(float(np.mean(rewards)), 4),
                "best_candidate_reward": round(float(np.max(rewards)), 4),
                "best_reward_so_far": round(best_train_reward, 4),
                "eval_reward": round(eval_reward, 4),
                "sigma": round(sigma, 5),
                "elapsed_seconds": round(elapsed, 3),
            }
            rows.append(row)
            write_csv(os.path.join(args.output, "es_results.csv"), rows)

            print(
                f"Generation {generation:3d} | steps {cumulative_steps:>8,} | "
                f"train best {best_train_reward:8.2f} | eval {eval_reward:8.2f} | "
                f"{elapsed:6.1f}s"
            )
    finally:
        pool.close()
        pool.join()

    train_time = time.perf_counter() - started
    final_eval = evaluate_weights(best_weights, args.eval_seeds)
    model = PolicyNetwork()
    load_flat_weights(model, best_weights)
    save_policy(
        os.path.join(args.output, "best_es.pt"),
        model,
        extra={"generation": generation, "best_train_reward": best_train_reward,
               "final_eval_reward": final_eval, "train_time_seconds": train_time},
    )

    with open(os.path.join(args.output, "es_summary.csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "target_steps", "actual_training_steps", "generations", "population",
            "training_time_seconds", "final_eval_reward", "train_seeds", "eval_seeds",
        ])
        writer.writeheader()
        writer.writerow({
            "target_steps": args.steps,
            "actual_training_steps": cumulative_steps,
            "generations": generation,
            "population": args.population,
            "training_time_seconds": round(train_time, 3),
            "final_eval_reward": round(final_eval, 4),
            "train_seeds": " ".join(map(str, args.train_seeds)),
            "eval_seeds": " ".join(map(str, args.eval_seeds)),
        })

    print(f"\nSaved best policy: {os.path.join(args.output, 'best_es.pt')}")
    print(f"Final evaluation reward: {final_eval:.2f} | training steps: {cumulative_steps:,} | time: {train_time:.1f}s")
    if cumulative_steps > args.steps:
        print("Note: the final complete ES generation can take the total slightly past the requested step budget.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
