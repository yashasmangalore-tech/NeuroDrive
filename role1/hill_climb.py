"""
hill_climb.py - a simple learning agent (random-search hill climbing).

How it works
  * The policy is linear: action = clip(W @ obs + b, -1, 1)  (16 numbers).
  * Every iteration we make a few randomly perturbed copies of the current
    weights, score each one (average reward over a few seeded episodes) and
    keep the best one ONLY if it beats the current best.
  * The step size (sigma) grows after a success and shrinks after a failure.
  * We use the same training seeds for every candidate so scores are comparable.

Outputs (in results/):
  hill_climb_reward.png    reward vs iteration plot
  hill_climb_log.csv       numbers behind the plot
  hill_climb_summary.txt   before / after on unseen seeds
  best_weights.npy         the best policy (use: python play.py --mode agent)

    python hill_climb.py                          # default run
    python hill_climb.py --iterations 300 --workers 4   # longer, on 4 CPU cores
    python hill_climb.py --watch                  # watch the result afterwards
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from agents import LinearPolicy, evaluate, run_episode
from car_env import CarEnv

_ENV = None   # one environment per worker process


def _init_worker():
    global _ENV
    _ENV = CarEnv()


def _score(job):
    """Score one candidate weight vector (runs in the main process or a worker)."""
    params, seeds = job
    global _ENV
    if _ENV is None:
        _ENV = CarEnv()
    return evaluate(_ENV, LinearPolicy(params), seeds)


def main():
    parser = argparse.ArgumentParser(description="Hill-climbing agent")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--candidates", type=int, default=6, help="perturbed copies tried per iteration")
    parser.add_argument("--train-episodes", type=int, default=3, help="episodes used to score a candidate")
    parser.add_argument("--sigma", type=float, default=0.3, help="starting size of the random perturbation")
    parser.add_argument("--workers", type=int, default=1, help="CPU processes (1 = no multiprocessing)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--watch", action="store_true", help="show the final policy driving in a window")
    parser.add_argument("--show", action="store_true", help="open the plot window as well as saving it")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    train_seeds = [1000 + i for i in range(args.train_episodes)]   # same seeds for every candidate
    test_seeds = [5000 + i for i in range(10)]                     # unseen seeds for the final check

    theta = np.zeros(LinearPolicy.N_PARAMS)    # start from a policy that does nothing
    best_score = _score((theta, train_seeds))
    start_params = theta.copy()
    sigma = args.sigma

    pool = Pool(args.workers, initializer=_init_worker) if args.workers > 1 else None
    log = [(0, best_score, best_score, sigma)]
    print(f"Hill climbing: {args.iterations} iterations x {args.candidates} candidates, "
          f"{args.train_episodes} episodes each, {args.workers} worker(s)")
    print(f"iteration   0  best reward {best_score:8.2f}")

    t0 = time.perf_counter()
    for it in range(1, args.iterations + 1):
        cands = [theta + sigma * rng.standard_normal(theta.shape) for _ in range(args.candidates)]
        jobs = [(c, train_seeds) for c in cands]
        scores = pool.map(_score, jobs) if pool else [_score(j) for j in jobs]

        j = int(np.argmax(scores))
        if scores[j] > best_score:
            theta, best_score = cands[j], scores[j]
            sigma = min(sigma * 1.1, 1.0)
        else:
            sigma = max(sigma * 0.97, 0.02)
        log.append((it, max(scores), best_score, sigma))

        if it % 10 == 0 or it == args.iterations:
            print(f"iteration {it:3d}  best reward {best_score:8.2f}   sigma {sigma:.3f}   "
                  f"({time.perf_counter() - t0:.0f}s)")
    if pool:
        pool.close()
        pool.join()
    train_time = time.perf_counter() - t0

    # ---- results ----------------------------------------------------------
    os.makedirs("results", exist_ok=True)
    LinearPolicy(theta).save(os.path.join("results", "best_weights.npy"))

    with open(os.path.join("results", "hill_climb_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "best_candidate_reward", "best_reward_so_far", "sigma"])
        w.writerows([(i, round(c, 3), round(b, 3), round(s, 4)) for i, c, b, s in log])

    env = CarEnv()
    before = [run_episode(env, LinearPolicy(start_params), seed=s) for s in test_seeds]
    after = [run_episode(env, LinearPolicy(theta), seed=s) for s in test_seeds]
    summary = (
        f"Hill climbing summary ({args.iterations} iterations, {train_time:.0f} s)\n"
        f"Evaluated on {len(test_seeds)} unseen seeds\n"
        f"  before training: avg reward {np.mean([r['reward'] for r in before]):8.2f}, "
        f"avg length {np.mean([r['length'] for r in before]):6.1f}, "
        f"avg progress {np.mean([r['progress'] for r in before]):6.1f}\n"
        f"  after training : avg reward {np.mean([r['reward'] for r in after]):8.2f}, "
        f"avg length {np.mean([r['length'] for r in after]):6.1f}, "
        f"avg progress {np.mean([r['progress'] for r in after]):6.1f}, "
        f"avg laps {np.mean([r['laps'] for r in after]):.1f}\n"
    )
    print("\n" + summary)
    with open(os.path.join("results", "hill_climb_summary.txt"), "w") as f:
        f.write(summary)

    # ---- plot -------------------------------------------------------------
    import matplotlib.pyplot as plt
    its = [r[0] for r in log]
    plt.figure(figsize=(8, 4.5))
    plt.plot(its, [r[1] for r in log], color="tab:blue", alpha=0.35, label="best candidate this iteration")
    plt.plot(its, [r[2] for r in log], color="tab:red", linewidth=2.2, label="best reward so far")
    plt.xlabel("iteration")
    plt.ylabel(f"average reward ({args.train_episodes} training episodes)")
    plt.title("Hill climbing: reward vs iteration")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out = os.path.join("results", "hill_climb_reward.png")
    plt.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if args.show:
        plt.show()

    if args.watch:
        print("Watching the trained policy (close the window to stop)...")
        viewer = CarEnv(render_mode="human")
        for ep in range(5):
            r = run_episode(viewer, LinearPolicy(theta), seed=test_seeds[ep], render=True)
            print(f"  watch episode {ep + 1}: reward {r['reward']:.1f}, progress {r['progress']:.0f}")
        viewer.close()


if __name__ == "__main__":
    main()