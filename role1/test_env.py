"""
test_env.py - quick sanity checks for the environment.  Run:  python test_env.py

Checks: Gymnasium API compliance, seeded resets, ray sensors, physics limits,
termination / truncation, and prints how many steps per second the env runs.
"""
import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from car_env import ACCEL, DRAG, MAX_SPEED_REF, RAY_RANGE, CarEnv, step_physics


def test_gymnasium_api():
    check_env(CarEnv(), skip_render_check=True)
    print("ok  Gymnasium env checker passed")


def test_seeded_reset():
    env = CarEnv()
    o1, _ = env.reset(seed=42)
    state1 = (env.x, env.y, env.heading)
    env.step(env.action_space.sample())              # change the state in between
    o2, _ = env.reset(seed=42)
    state2 = (env.x, env.y, env.heading)
    assert np.array_equal(o1, o2) and state1 == state2, "same seed must give the same start"
    env.reset(seed=43)
    assert (env.x, env.y, env.heading) != state1, "different seeds should give different starts"
    print("ok  reset(seed=...) gives the same start for the same seed")


def test_observation_and_actions():
    env = CarEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (7,) and env.observation_space.contains(obs)
    assert env.action_space.shape == (2,)
    for _ in range(300):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        if term or trunc:
            env.reset()
    print("ok  observations are 7 numbers inside the declared bounds")


def test_rays():
    env = CarEnv()
    env.reset(seed=0, options={"start_index": 0})
    d = env.track.cast_rays((env.x, env.y), env.heading + np.array([0.0]), RAY_RANGE)
    assert 0 < d[0] <= RAY_RANGE
    # a ray pointing straight at the nearest wall from the centerline must be about half_width long
    t = env.track
    env.x, env.y = t.center[0]
    side = t.tangent_angle[0] + np.pi / 2
    d = t.cast_rays((env.x, env.y), np.array([side]), RAY_RANGE)[0]
    assert abs(d - t.half_width) < 0.2, f"expected about {t.half_width}, got {d}"
    # nothing to hit within range -> max range
    far = t.cast_rays((1000.0, 1000.0), np.array([0.0]), RAY_RANGE)[0]
    assert far == RAY_RANGE
    print("ok  ray sensors hit walls at the right distance and cap at max range")


def test_physics():
    x, y, h, v = 0.0, 0.0, 0.0, 0.0
    for _ in range(600):
        x, y, h, v = step_physics(x, y, h, v, 0.0, 1.0)
    assert abs(v - MAX_SPEED_REF) < 0.05, v                 # top speed = ACCEL / DRAG
    for _ in range(100):
        x, y, h, v = step_physics(x, y, h, v, 0.0, -1.0)
    assert v == 0.0                                         # braking stops the car and never reverses
    print(f"ok  top speed is {MAX_SPEED_REF:.1f} (ACCEL/DRAG), braking never goes below 0")


def test_termination_and_truncation():
    env = CarEnv()
    env.reset(seed=1)
    steps, term = 0, False
    while not term:                                         # doing nothing -> stall after 2 s
        _, r, term, trunc, info = env.step([0.0, 0.0])
        steps += 1
    assert info["stalled"] and steps == 20 and r < -9.0, (steps, r)

    env = CarEnv()
    env.reset(seed=1)
    term = False
    while not term:                                         # full steer + gas -> leaves the road
        _, r, term, trunc, info = env.step([1.0, 1.0])
    assert info["crashed"] and r < -9.0

    env = CarEnv(max_steps=25, stall_seconds=None)          # no stall rule, short time limit
    env.reset(seed=1)
    for i in range(25):
        _, r, term, trunc, info = env.step([0.0, 0.0])
    assert trunc and not term
    print("ok  stall / crash end the episode (terminated), the time limit truncates it")


def test_progress_reward():
    """A hand-written driver should make positive progress and earn positive reward."""
    env = CarEnv()
    obs, _ = env.reset(seed=3)
    total = 0.0
    for _ in range(100):
        steer = 1.5 * (obs[3] + obs[4] - obs[1] - obs[0])   # steer towards the open side
        obs, r, term, trunc, info = env.step([steer, 0.4])
        total += r
        if term or trunc:
            break
    assert info["progress"] > 20, info
    print(f"ok  simple driver made {info['progress']:.1f} units of progress (reward {total:.1f})")


def benchmark(seconds=3.0):
    env = CarEnv()
    env.reset(seed=0)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        n += 1
        if term or trunc:
            env.reset()
    print(f"speed: {n / seconds:,.0f} steps per second  "
          f"(a 1000-step episode takes about {1000 * seconds / n * 1000:.0f} ms)")


if __name__ == "__main__":
    test_gymnasium_api()
    test_seeded_reset()
    test_observation_and_actions()
    test_rays()
    test_physics()
    test_termination_and_truncation()
    test_progress_reward()
    benchmark()
    print("\nAll checks passed.")