"""
agents.py - small helpers shared by the scripts.

  LinearPolicy : action = clip(W @ obs + b, -1, 1)   (plain NumPy, no torch needed)
  run_episode  : play one full episode and return a summary dict
  evaluate     : average reward of a policy over several seeded episodes
"""
import numpy as np


class LinearPolicy:
    """A tiny policy: 2 actions = W (2x7) @ observation (7) + b (2)."""

    N_OBS = 7
    N_ACT = 2
    N_PARAMS = N_ACT * N_OBS + N_ACT   # 16 numbers in total

    def __init__(self, params=None):
        self.params = np.zeros(self.N_PARAMS) if params is None else np.asarray(params, dtype=np.float64)
        self._unpack()

    def _unpack(self):
        self.W = self.params[: self.N_ACT * self.N_OBS].reshape(self.N_ACT, self.N_OBS)
        self.b = self.params[self.N_ACT * self.N_OBS:]

    def act(self, obs):
        return np.clip(self.W @ obs + self.b, -1.0, 1.0)

    def __call__(self, obs):
        return self.act(obs)

    def save(self, path):
        np.save(path, self.params)

    @classmethod
    def load(cls, path):
        return cls(np.load(path))


def run_episode(env, policy_fn, seed=None, render=False):
    """Play one episode. `policy_fn(obs) -> action`. Always stops on terminated or truncated."""
    obs, info = env.reset(seed=seed)
    total, length = 0.0, 0
    terminated = truncated = False
    if render:
        env.render()
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(policy_fn(obs))
        total += reward
        length += 1
        if render:
            env.render()
    return {
        "reward": total,
        "length": length,
        "progress": info["progress"],
        "laps": info["laps"],
        "crashed": info["crashed"],
        "stalled": info["stalled"],
        "timed_out": bool(truncated and not terminated),
    }


def evaluate(env, policy_fn, seeds):
    """Average episode reward of `policy_fn` over the given reset seeds."""
    return float(np.mean([run_episode(env, policy_fn, seed=s)["reward"] for s in seeds]))