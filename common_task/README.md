# Common task: 2D car Gymnasium environment

A custom Gymnasium environment where a 2D car drives around a closed track using
5 ray sensors, plus a random-agent baseline and a hill-climbing agent.

## Setup
```
pip install -r requirements.txt     # gymnasium, numpy, matplotlib, pygame (torch not needed)
python test_env.py                  # optional sanity checks
```

## Run it
| Command | What it does |
|---|---|
| `python play.py` | **You drive** (arrow keys or WASD, R restart, Esc quit) |
| `python play.py --mode agent` | Watch the trained agent (needs `hill_climb.py` run first) |
| `python random_agent.py` | 10 random episodes, prints and logs average reward and length |
| `python random_agent.py --render` | Same, but watch it in a window |
| `python hill_climb.py` | Train the simple agent, save plot and weights |
| `python hill_climb.py --workers 4` | Same, using 4 CPU cores |
| `python hill_climb.py --watch` | Train, then watch the result |
| `python test_env.py` | Checks (seeded reset, sensors, physics, termination) and a speed benchmark |

Outputs go to `results/` (CSV logs, `hill_climb_reward.png`, `best_weights.npy`).

## Files
- `track.py`      fixed closed-loop track, progress lookup, vectorised ray casting
- `car_env.py`    `CarEnv` (Gymnasium env), physics, reward, Pygame rendering
- `agents.py`     `LinearPolicy`, `run_episode`, `evaluate`
- `random_agent.py`, `hill_climb.py`, `play.py`, `test_env.py`

## Design summary
- **Observation (7):** 5 ray distances (-60, -30, 0, 30, 60 deg, range 30, normalised), speed / top speed, previous steering.
- **Action (2):** steer and throttle in [-1, 1]. Negative throttle brakes; there is no reverse.
- **Physics:** kinematic bicycle model with drag. Top speed = ACCEL / DRAG, about 12 units/s. `dt = 0.1 s`.
- **Reward:** progress along the track - 0.01 per step; -10 on crash, leaving the road or stalling.
- **Terminated:** crash / off road / speed below 0.2 for 2 s. **Truncated:** 1000 steps (100 simulated seconds).
- **Reset:** `reset(seed=...)` uses only `self.np_random`, so the same seed gives the same start.
- Rendering only starts with `render_mode="human"`, so training is headless and fast.
- To play with the exact training step, use `python play.py --dt 0.1` (it looks choppier; the default 1/30 s is smoother).


## Demo

🎥 **Project Demonstration:**  
[Watch the demo video on Google Drive](https://drive.google.com/file/d/1w7ydtD7_UuFNXFOhEuW1pH-FFGIg__g8/view?usp=sharing)
