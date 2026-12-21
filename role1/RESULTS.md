# Role 1 — Experimental Results

## 1. Objective

This experiment compares three approaches for controlling the 2D car environment:

1. **Evolution Strategy (ES):** a hand-written population-based optimiser for the shared neural policy.
2. **PPO from scratch:** Stable-Baselines3 PPO with a randomly initialised actor.
3. **ES-pretrained PPO:** PPO whose actor is initialised with the best policy found by ES.

The environment interface was kept unchanged: seven observation values and two continuous actions in `[-1, 1]`.

## 2. Experimental setup

### Shared neural policy

The ES policy is a PyTorch multilayer perceptron:

```text
Input (7) → Linear(16) → Tanh → Linear(16) → Tanh → Linear(2)
```

The output layer is linear. The resulting action is clipped to the action range expected by the environment. The policy parameters can be flattened into one vector so ES can perturb and update the full network.

### Evolution Strategy

| Setting | Value |
|---|---:|
| Target environment steps | 500,000 |
| Actual environment steps | 512,393 |
| Generations | 122 |
| Population | 32 |
| `sigma` | 0.1 |
| Learning rate | 0.02 |
| Worker processes | 8 |
| Training seeds | 1000, 1001 |
| Evaluation seeds | 5000–5009 |
| Training time | 69.236 s |
| Final mean evaluation reward | **3,058.15** |

ES uses rank-based fitness shaping. Each generation evaluates every population member on the fixed training seeds and updates the parameter vector using the weighted perturbation directions. A complete generation is evaluated before the step budget is checked again, which explains why the actual total (512,393) is slightly above the 500,000 target. Evaluation episodes for the plotted curve are excluded from the training-step count.

### PPO from scratch

| Setting | Value |
|---|---|
| Requested timesteps per run | 500,000 |
| Actual timesteps per run | 507,904 |
| Parallel environments | 8 |
| Seeds | 0 and 1 |
| Evaluation seeds | 5000–5009 |
| Evaluation action mode | Deterministic |
| Evaluation interval | 25,000 timesteps |
| Device | CPU |

The actor has two 16-unit hidden layers; the critic has two 64-unit hidden layers. Both use `Tanh` activations. Main PPO settings: learning rate `3e-4`, `n_steps=1024`, batch size `256`, 10 epochs, and `gamma=0.99`.

### ES-pretrained PPO

The pretrained PPO runs use the same PPO setup, seeds, and evaluation seeds as the scratch runs. The ES hidden layers and output layer are copied into the PPO actor; the critic starts independently. `log_std_init=-2` is used to keep initial action noise small.

Before training, the transferred PPO actor achieved the same deterministic evaluation reward as the saved ES policy: **3,058.15**. This is the weight-transfer sanity check. The requested PPO budget was 500,000 timesteps; each run logged 507,904 actual timesteps due to vectorised rollout increments.

## 3. Final evaluation results

The values below are the final deterministic evaluation rewards recorded in the uploaded CSV files.

| Method | Seed / run | Final evaluation reward |
|---|---:|---:|
| Hill-climbing reference | Existing project result | 3,070.89 |
| Evolution Strategy | One ES run | **3,058.15** |
| PPO from scratch | Seed 0 | 2,847.17 |
| PPO from scratch | Seed 1 | 2,850.61 |
| PPO from scratch | Mean of two seeds | **2,848.89** |
| ES-pretrained PPO | Seed 0 | 3,056.23 |
| ES-pretrained PPO | Seed 1 | 3,049.02 |
| ES-pretrained PPO | Mean of two seeds | **3,052.62** |

The hill-climbing value (3,070.89) comes from the existing project's saved summary, which reports an evaluation across 10 unseen seeds. It is included as a reference point; it should not be treated as a perfectly matched statistical comparison unless the exact evaluation seeds and conditions are confirmed to be identical.

## 4. Training-time results

| Method | Run | Training time |
|---|---:|---:|
| ES | One run | 69.24 s |
| PPO from scratch | Seed 0 | 266.53 s |
| PPO from scratch | Seed 1 | 249.18 s |
| PPO from scratch | Mean | 257.86 s |
| ES-pretrained PPO, PPO run (ES excluded) | Seed 0 | 291.44 s |
| ES-pretrained PPO, PPO run (ES excluded) | Seed 1 | 305.88 s |
| ES-pretrained PPO, ES + PPO pipeline | Seed 0 | 360.68 s |
| ES-pretrained PPO, ES + PPO pipeline | Seed 1 | 375.12 s |
| ES-pretrained PPO, ES + PPO pipeline | Mean | 367.90 s |

The assignment's end-to-end pretrained-PPO time is reported as **ES training time + PPO run time**. The ES cost is therefore added to each pretrained run in the pipeline-time rows above. The PPO-run times excluding ES are also shown to make the accounting transparent.

These timings were measured on the local CPU setup and are hardware-dependent; they should not be assumed to be identical on another computer.

## 5. Interpretation

### ES compared with PPO from scratch

ES reached a final mean evaluation reward of 3,058.15, while PPO from scratch averaged 2,848.89 across its two seeds. In these runs, ES finished approximately 209.26 reward points above scratch PPO and required substantially less wall-clock training time.

The ES curve shows a long early period with low evaluation reward followed by a sharp improvement later in training. This indicates that the successful policy was discovered relatively late in the ES run.

### Effect of ES initialisation on PPO

The weight-transfer check succeeded: before PPO training, the transferred actor achieved the same evaluation reward as the ES policy (3,058.15). After training, pretrained PPO averaged 3,052.62 across its two seeds. This is approximately 203.73 points higher than scratch PPO's mean and only about 5.53 points below the original ES evaluation result.

The pretrained PPO runs therefore retained almost all of the ES policy's performance. In these experiments, PPO fine-tuning did not improve the ES result; the final pretrained mean was slightly lower than the initial ES score. The benefit demonstrated here is that ES initialisation gave PPO a strong starting policy and a much higher final reward than PPO trained from scratch.

### Run-to-run variation

The two scratch PPO final rewards differ by about 3.44 points. The two pretrained PPO final rewards differ by about 7.20 points. These are only two seeds per PPO condition, so the comparison is encouraging but should not be presented as a large-sample statistical result.

## 6. Figures and generated files

The comparison script generates:

- `results/comparison.png` — evaluation reward against cumulative training environment steps.
- `results/training_times.csv` — training-time summary.

Training logs and model files include:

- `results/es_results.csv`
- `results/es_summary.csv`
- `results/best_es.pt`
- `results/ppo_results.csv`
- `results/pretrained_results.csv`
- `results/ppo_scratch_seed_0.zip` and `results/ppo_scratch_seed_1.zip`
- `results/ppo_pretrained_seed_0.zip` and `results/ppo_pretrained_seed_1.zip`

If the generated plot is included in the submission, place it at `results/comparison.png` so the filename matches the command-line script's default output.

## 7. Conclusion

For this environment and the tested configurations, the hand-written Evolution Strategy reached a strong policy in about 69 seconds. PPO trained from scratch learned a capable policy but finished at a lower mean evaluation reward and took longer. Initialising PPO with the best ES policy successfully transferred the learned behaviour: the initial deterministic PPO evaluation matched ES, and the final pretrained PPO mean remained close to that score while outperforming PPO from scratch.

The experiments support the usefulness of ES-to-PPO policy initialisation for this task. They do not establish that pretrained PPO is universally better; the conclusion is limited to the tested environment, hyperparameters, training budgets, and two PPO seeds per condition.
