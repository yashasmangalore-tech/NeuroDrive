# NeuroDrive — 2D Car Environment and Role 1 AI/ML

This project is a 2D car-driving task built with Gymnasium. The car drives around a closed track using five ray sensors. Role 1 adds a neural-network policy, a hand-written Evolution Strategy (ES), Proximal Policy Optimization (PPO), and an experiment comparison.

The original environment files are kept separate from the Role 1 training scripts. **Do not change the environment's observation or action spaces for these experiments.**

## Project structure

The following files should be together in the same project folder:

```text
NeuroDrive/
├── car_env.py
├── track.py
├── agents.py
├── random_agent.py
├── hill_climb.py
├── play.py
├── test_env.py
├── requirements.txt
├── policy.py
├── es.py
├── ppo_scratch.py
├── ppo_pretrained.py
├── compare_plots.py
├── requirements_role1.txt
├── README.md
├── RESULTS.md
└── results/
```

Run the commands below from this folder, where `car_env.py` is located. The Role 1 scripts import `CarEnv` from `car_env.py`; keeping the files together avoids `ModuleNotFoundError: No module named 'car_env'`.

## Environment interface

- **Observation:** 7 floating-point values — five normalised ray distances at -60°, -30°, 0°, 30° and 60°, normalised speed, and previous steering.
- **Action:** 2 floating-point values in `[-1, 1]` — steering and throttle. Negative throttle brakes; the car does not reverse.
- **Episode end:** crash, leaving the road, standing still for 2 seconds, or the 1,000-step time limit.
- **Reproducibility:** the environment supports seeded resets.
- **Training mode:** `CarEnv()` is headless; rendering is not used during training.

## Installation

Use the Python 3.12 environment that already has PyTorch installed. Install the common-task dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install the additional Role 1 dependency:

```powershell
python -c "import torch; print('PyTorch before:', torch.__version__)"
python -m pip install -r requirements_role1.txt
python -c "import torch; print('PyTorch after:', torch.__version__)"
```

Check that the PyTorch version is unchanged. PyTorch is intentionally not listed in `requirements_role1.txt`, so it is not explicitly reinstalled by this project requirements file.

## Role 1 implementation

### 1. Shared policy — `policy.py`

A PyTorch multilayer perceptron maps the seven observations to two continuous actions:

```text
7 → 16 → 16 → 2
```

The hidden layers use `Tanh`. The output layer is linear; actions are clipped to the environment's `[-1, 1]` range. Helpers convert the network parameters to and from a single flat vector. A NumPy forward pass is included for faster ES rollouts.

Test the policy first:

```powershell
python policy.py
```

### 2. Evolution Strategy — `es.py`

The ES implementation is written directly in this project. It creates a population of perturbed parameter vectors, evaluates the candidates on fixed training seeds, applies rank-based fitness shaping, and updates the central parameter vector using a weighted noise update.

Default settings:

- 500,000 target environment steps
- Population: 32
- Perturbation standard deviation (`sigma`): 0.1
- Learning rate: 0.02
- 8 worker processes
- Training seeds: 1000 and 1001
- Evaluation seeds: 5000–5009

Run a small test first:

```powershell
python es.py --steps 20000 --population 8 --workers 2 --train-seeds 1000 --eval-seeds 5000 5001
```

Run the full default experiment:

```powershell
python es.py
```

Main outputs: `results/best_es.pt`, `results/es_results.csv`, and `results/es_summary.csv`.

The ES loop completes full generations. Therefore, the actual step count can be slightly higher than the requested budget. Every step taken by every population candidate is counted. Separate evaluation episodes used to draw the reward curve are excluded from the training-step counter.

### 3. PPO from scratch — `ppo_scratch.py`

PPO is provided by Stable-Baselines3 and uses eight parallel `CarEnv` instances. Each worker is monitored for episode logging. Training uses the CPU.

The policy network has two 16-unit actor hidden layers and two 64-unit critic hidden layers, with `Tanh` activation. The main PPO settings are learning rate `3e-4`, rollout length `1024`, batch size `256`, 10 epochs, and discount factor `0.99`.

Run:

```powershell
python ppo_scratch.py
```

The default run trains seeds 0 and 1 sequentially, for 500,000 requested timesteps each. Outputs include model ZIP files, per-seed CSV files, `results/ppo_results.csv`, and `results/ppo_scratch_summary.csv`.

### 4. ES-pretrained PPO — `ppo_pretrained.py`

Run ES first so that `results/best_es.pt` exists. The bonus script copies the ES policy's two hidden layers and output layer into PPO's actor. The critic is initialised separately. PPO uses `log_std_init=-2` to keep the initial exploration noise small.

Before PPO training, the script evaluates the transferred actor deterministically and compares it with the ES policy. This is the weight-transfer sanity check.

Run:

```powershell
python ppo_pretrained.py
```

The default run uses seeds 0 and 1. Outputs include pretrained PPO model ZIP files, per-seed logs, `results/pretrained_results.csv`, and `results/pretrained_summary.csv`.

### 5. Plot and compare — `compare_plots.py`

After ES, scratch PPO, and pretrained PPO have completed, run:

```powershell
python compare_plots.py
```

This creates `results/comparison.png` and `results/training_times.csv`.

## Recommended run order

1. `python policy.py`
2. Optional ES smoke test, then `python es.py`
3. `python ppo_scratch.py`
4. `python ppo_pretrained.py`
5. `python compare_plots.py`

Run one training script at a time. The default ES and PPO configurations use the available CPU workers/environments. On Windows, keep the scripts' `if __name__ == "__main__":` entry points and `multiprocessing.freeze_support()` calls intact.

## Challenges faced and fixes

| Challenge | Fix used |
|---|---|
| The new scripts could not import `car_env.py` when they were placed in a separate `role1` subfolder. | Keep the Role 1 scripts beside `car_env.py` and run commands from the project root. |
| ES rollouts needed to be fast enough for a population of candidate networks. | Added a NumPy forward pass and evaluated candidates in parallel using eight worker processes. |
| Windows multiprocessing can fail or recursively start processes if scripts are not protected. | Used top-level worker functions, a worker initialiser, the `spawn` context, `if __name__ == "__main__":`, and `freeze_support()`. Each worker creates its own environment and sets PyTorch to one thread. |
| A fair ES/PPO comparison needs consistent evaluation conditions. | Used the same fixed evaluation seeds (5000–5009) and deterministic actions for evaluation. Evaluation rollouts are logged separately from training steps. |
| Transferring ES weights into PPO is not automatic because the two libraries organise actor layers differently. | Explicitly copied the two hidden-layer weights and output-layer weights into the matching Stable-Baselines3 actor layers, then checked the initial deterministic reward before training. |
| PPO's exploration noise could disturb the transferred ES behaviour. | Set `log_std_init=-2` for the pretrained PPO experiment. |
| Vectorised PPO and full-generation ES do not always stop at exactly the requested number of steps. | Logged the actual environment-step totals and documented the small overshoot rather than reporting the target as the actual total. |

## Results

The experiment results, training-time table, interpretation, and limitations are documented in [`RESULTS.md`](RESULTS.md).
