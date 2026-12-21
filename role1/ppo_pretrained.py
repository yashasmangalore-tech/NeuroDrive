"""Bonus experiment: initialise PPO's actor with the best Evolution Strategy policy."""

import argparse
import csv
import os
import multiprocessing as mp

from ppo_scratch import train_ppo_runs


def main():
    parser = argparse.ArgumentParser(description="Train PPO starting from the saved ES policy.")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(range(5000, 5010)))
    parser.add_argument("--es-policy", default="results/best_es.pt")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    if not os.path.isfile(args.es_policy):
        parser.error(f"ES checkpoint not found: {args.es_policy}. Run es.py first.")

    summaries = train_ppo_runs(
        seeds=args.seeds,
        total_timesteps=args.steps,
        eval_freq=args.eval_freq,
        eval_seeds=args.eval_seeds,
        output_dir=args.output,
        algorithm="ppo_pretrained",
        pretrained_path=args.es_policy,
    )

    es_time = 0.0
    es_summary_path = os.path.join(args.output, "es_summary.csv")
    if os.path.isfile(es_summary_path):
        with open(es_summary_path, newline="", encoding="utf-8") as file:
            es_time = float(next(csv.DictReader(file))["training_time_seconds"])

    # Count the one-time ES training cost when comparing the pretrained pipeline.
    path = os.path.join(args.output, "pretrained_summary.csv")
    fields = list(summaries[0].keys()) + ["es_time_seconds", "total_pipeline_time_seconds"]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            row = dict(summary)
            row["es_time_seconds"] = round(es_time, 3)
            row["total_pipeline_time_seconds"] = round(es_time + summary["train_time_seconds"], 3)
            writer.writerow(row)

    print(f"\nES time added to each pretrained PPO run: {es_time:.1f}s")
    print("The pretrained pipeline time is reported as ES training time + PPO training time.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
