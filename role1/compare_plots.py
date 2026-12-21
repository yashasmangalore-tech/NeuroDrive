"""Plot ES, scratch PPO, and ES-pretrained PPO evaluation reward against steps."""

import argparse
import csv
import glob
import os

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_runs(pattern):
    runs = []
    for path in sorted(glob.glob(pattern)):
        rows = read_csv(path)
        if rows:
            runs.append(rows)
    return runs


def plot_run(ax, rows, label, alpha=0.25, linewidth=1.2):
    steps = [int(row["env_steps"]) for row in rows]
    rewards = [float(row["eval_reward"]) for row in rows]
    ax.plot(steps, rewards, alpha=alpha, linewidth=linewidth, label=label)
    return steps, rewards


def add_mean_curve(ax, runs, label):
    if not runs:
        return
    # Evaluation is scheduled on a common interval, so align shared step values.
    curves = {}
    for rows in runs:
        for row in rows:
            step = int(row["env_steps"])
            curves.setdefault(step, []).append(float(row["eval_reward"]))
    steps = sorted(curves)
    means = [float(np.mean(curves[step])) for step in steps]
    ax.plot(steps, means, linewidth=2.5, label=label)


def main():
    parser = argparse.ArgumentParser(description="Compare saved ES and PPO training curves.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    es_path = os.path.join(args.results, "es_results.csv")
    if not os.path.isfile(es_path):
        parser.error(f"Missing {es_path}. Run es.py first.")

    es_rows = read_csv(es_path)
    scratch_runs = load_runs(os.path.join(args.results, "ppo_scratch_seed_*.csv"))
    pretrained_runs = load_runs(os.path.join(args.results, "ppo_pretrained_seed_*.csv"))

    figure, axis = plt.subplots(figsize=(10, 6))
    plot_run(axis, es_rows, "ES", alpha=0.9, linewidth=2.3)
    for index, run in enumerate(scratch_runs):
        plot_run(axis, run, f"PPO scratch seed {index + 1}", alpha=0.22)
    add_mean_curve(axis, scratch_runs, "PPO scratch mean")
    for index, run in enumerate(pretrained_runs):
        plot_run(axis, run, f"ES-pretrained PPO seed {index + 1}", alpha=0.22)
    add_mean_curve(axis, pretrained_runs, "ES-pretrained PPO mean")

    axis.set_xlabel("Cumulative training environment steps")
    axis.set_ylabel("Mean deterministic evaluation reward")
    axis.set_title("Evolution Strategy vs PPO")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()

    output = args.output or os.path.join(args.results, "comparison.png")
    figure.savefig(output, dpi=160)
    print(f"Saved reward comparison to {output}")

    # Build a compact training-time table from the saved summaries.
    time_rows = []
    es_summary = os.path.join(args.results, "es_summary.csv")
    if os.path.isfile(es_summary):
        row = read_csv(es_summary)[0]
        time_rows.append(("ES", "-", float(row["training_time_seconds"])))

    for summary_name, label, time_key in [
        ("ppo_scratch_summary.csv", "PPO scratch", "train_time_seconds"),
        ("pretrained_summary.csv", "ES-pretrained PPO (ES + PPO)", "total_pipeline_time_seconds"),
    ]:
        summary_path = os.path.join(args.results, summary_name)
        if os.path.isfile(summary_path):
            for row in read_csv(summary_path):
                time_rows.append((label, row["seed"], float(row.get(time_key, row.get("train_time_seconds", 0)))))

    if time_rows:
        table_path = os.path.join(args.results, "training_times.csv")
        with open(table_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["run", "seed", "time_seconds", "time_minutes"])
            for name, seed, seconds in time_rows:
                writer.writerow([name, seed, round(seconds, 3), round(seconds / 60.0, 2)])
        print("\nTraining times:")
        for name, seed, seconds in time_rows:
            suffix = f" (seed {seed})" if seed != "-" else ""
            print(f"  {name}{suffix}: {seconds:.1f}s ({seconds / 60.0:.2f} min)")
        print(f"Saved training-time table to {table_path}")
    else:
        print("No training summaries found yet; run PPO scripts to create the timing table.")


if __name__ == "__main__":
    main()
