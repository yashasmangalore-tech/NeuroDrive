"""
play.py - SEE the environment: drive the car yourself, or watch a trained agent.

    python play.py                                   # you drive (arrow keys / WASD)
    python play.py --mode agent                      # watch results/best_weights.npy drive
    python play.py --mode agent --fps 30             # same, but 3x faster
    python play.py --mode human --dt 0.1             # feel the exact training physics (choppier)

Keys (human mode)
    UP / W      gas            DOWN / S    brake
    LEFT / A    steer left     RIGHT / D   steer right
    R           restart        ESC / Q     quit

Note: in human mode the physics step is 1/30 s by default so it looks smooth.
It is the same car model, just simulated in finer steps. Training always uses dt = 0.1.
"""
import argparse

import numpy as np
import pygame

from agents import LinearPolicy
from car_env import CarEnv

STEER_RATE = 4.0   # how fast the (keyboard) steering moves towards full lock, per second


def main():
    parser = argparse.ArgumentParser(description="Drive or watch the car")
    parser.add_argument("--mode", choices=["human", "agent"], default="human")
    parser.add_argument("--weights", default="results/best_weights.npy", help="policy file for --mode agent")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dt", type=float, default=None, help="physics step (human default 1/30, agent 0.1)")
    parser.add_argument("--fps", type=int, default=None, help="window speed (frames per second)")
    parser.add_argument("--stall", action="store_true", help="end the run if you stand still for 2 s")
    args = parser.parse_args()

    dt = args.dt if args.dt else (1 / 30 if args.mode == "human" else 0.1)
    env = CarEnv(render_mode="human", dt=dt, render_fps=args.fps,
                 stall_seconds=2.0 if (args.stall or args.mode == "agent") else None)

    policy = None
    if args.mode == "agent":
        try:
            policy = LinearPolicy.load(args.weights)
        except FileNotFoundError:
            print(f"Could not find {args.weights}. Run  python hill_climb.py  first to create it.")
            return

    seed = args.seed
    obs, _ = env.reset(seed=seed)
    env.render()                 # opens the window
    steer = 0.0
    pause = 0                    # frames to wait after an episode ends

    while True:
        for ev in pygame.event.get(pygame.KEYDOWN):
            if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                env.close()
                return
            if ev.key == pygame.K_r:
                seed += 1
                obs, _ = env.reset(seed=seed)

        if pause > 0:                       # showing the "crashed" banner
            pause -= 1
            env.render()
            if pause == 0:
                seed += 1
                obs, _ = env.reset(seed=seed)
            continue

        if policy is not None:
            action = policy(obs)
        else:
            keys = pygame.key.get_pressed()
            target = (keys[pygame.K_LEFT] or keys[pygame.K_a]) - (keys[pygame.K_RIGHT] or keys[pygame.K_d])
            steer += float(np.clip(target - steer, -STEER_RATE * dt, STEER_RATE * dt))
            throttle = (keys[pygame.K_UP] or keys[pygame.K_w]) - (keys[pygame.K_DOWN] or keys[pygame.K_s])
            action = np.array([steer, throttle], dtype=np.float32)

        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            if info["crashed"]:
                env.banner = "CRASHED"
            elif info["stalled"]:
                env.banner = "STOPPED"
            else:
                env.banner = "TIME UP"
            print(f"episode over: {env.banner.lower()}, reward {env.episode_reward:.1f}, "
                  f"progress {info['progress']:.0f}, laps {info['laps']}")
            pause = int(1.5 * env.render_fps)
            steer = 0.0
        env.render()


if __name__ == "__main__":
    main()