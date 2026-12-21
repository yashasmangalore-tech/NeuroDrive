"""
random_agent.py - baseline: an agent that picks random actions.

Runs 10 episodes (default), prints the reward and length of each one and the
averages, and saves them to results/random_agent_log.csv.

    python random_agent.py                 # headless, fast
    python random_agent.py --render        # watch it crash (opens a window)
    python random_agent.py --episodes 20 --seed 5
"""
import argparse
import csv
import os

import numpy as np

from agents import run_episode
from car_env import CarEnv


def main():
    parser = argparse.ArgumentParser(description="Random agent baseline")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0, help="episode i uses reset seed (seed + i)")
    parser.add_argument("--render", action="store_true", help="show the Pygame window")
    parser.add_argument("--fps", type=int, default=None, help="render speed (default 10 = real time)")
    args = parser.parse_args()

    env = CarEnv(render_mode="human" if args.render else None, render_fps=args.fps)
    env.action_space.seed(args.seed)          # makes the random actions reproducible

    rows = []
    print(f"Random agent, {args.episodes} episodes")
    for ep in range(args.episodes):
        result = run_episode(env, lambda obs: env.action_space.sample(), seed=args.seed + ep, render=args.render)
        rows.append(result)
        why = "crashed" if result["crashed"] else "stalled" if result["stalled"] else "time limit"
        print(f"  episode {ep + 1:2d}: reward {result['reward']:8.2f}   length {result['length']:4d}   ({why})")
    env.close()

    avg_reward = float(np.mean([r["reward"] for r in rows]))
    avg_length = float(np.mean([r["length"] for r in rows]))
    print(f"\nAverage reward : {avg_reward:.2f}")
    print(f"Average length : {avg_length:.1f} steps")

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "random_agent_log.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "length", "progress", "crashed", "stalled"])
        for i, r in enumerate(rows, 1):
            writer.writerow([i, round(r["reward"], 3), r["length"], round(r["progress"], 3), r["crashed"], r["stalled"]])
        writer.writerow([])
        writer.writerow(["average", round(avg_reward, 3), round(avg_length, 1)])
    print(f"Saved log to {path}")


if __name__ == "__main__":
    main()