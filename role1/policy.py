"""Shared PyTorch policy used by Evolution Strategy and PPO."""

import numpy as np
import torch
from torch import nn


OBS_SIZE = 7
ACTION_SIZE = 2


class PolicyNetwork(nn.Module):
    """7 -> 16 -> 16 -> 2 MLP. The output layer is intentionally linear."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(OBS_SIZE, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, ACTION_SIZE),
        )

    def forward(self, observation):
        return self.layers(observation)

    def act(self, observation):
        """Return one environment action as a clipped NumPy array."""
        obs = torch.as_tensor(observation, dtype=torch.float32)
        with torch.no_grad():
            action = self(obs).cpu().numpy()
        return np.clip(action, -1.0, 1.0).astype(np.float32)


def flatten_weights(model):
    """Copy all parameters into one flat float32 NumPy vector."""
    parts = [parameter.detach().cpu().numpy().ravel() for parameter in model.parameters()]
    return np.concatenate(parts).astype(np.float32, copy=True)


def load_flat_weights(model, flat_weights):
    """Load a flat vector into a model, in PyTorch parameter order."""
    flat = np.asarray(flat_weights, dtype=np.float32).reshape(-1)
    expected = sum(parameter.numel() for parameter in model.parameters())
    if flat.size != expected:
        raise ValueError(f"Expected {expected} parameters, received {flat.size}.")

    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            values = torch.from_numpy(flat[offset:offset + count]).view_as(parameter)
            parameter.copy_(values)
            offset += count


def numpy_forward(flat_weights, observation):
    """Fast NumPy forward pass; returns clipped [steer, throttle]."""
    flat = np.asarray(flat_weights, dtype=np.float32).reshape(-1)
    obs = np.asarray(observation, dtype=np.float32).reshape(OBS_SIZE)

    expected = (OBS_SIZE * 16 + 16) + (16 * 16 + 16) + (16 * ACTION_SIZE + ACTION_SIZE)
    if flat.size != expected:
        raise ValueError(f"Expected {expected} parameters, received {flat.size}.")

    offset = 0
    w1 = flat[offset:offset + 16 * OBS_SIZE].reshape(16, OBS_SIZE)
    offset += 16 * OBS_SIZE
    b1 = flat[offset:offset + 16]
    offset += 16
    w2 = flat[offset:offset + 16 * 16].reshape(16, 16)
    offset += 16 * 16
    b2 = flat[offset:offset + 16]
    offset += 16
    w3 = flat[offset:offset + ACTION_SIZE * 16].reshape(ACTION_SIZE, 16)
    offset += ACTION_SIZE * 16
    b3 = flat[offset:offset + ACTION_SIZE]

    hidden = np.tanh(w1 @ obs + b1)
    hidden = np.tanh(w2 @ hidden + b2)
    action = w3 @ hidden + b3
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def save_policy(path, model, extra=None):
    """Save a checkpoint that can also be loaded by PPO's actor-transfer code."""
    checkpoint = {
        "state_dict": model.state_dict(),
        "flat_weights": torch.from_numpy(flatten_weights(model)),
        "obs_size": OBS_SIZE,
        "action_size": ACTION_SIZE,
        "architecture": [OBS_SIZE, 16, 16, ACTION_SIZE],
    }
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)


def load_policy(path):
    """Load a saved checkpoint and return (model, flat_weights, checkpoint)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("obs_size") != OBS_SIZE or checkpoint.get("action_size") != ACTION_SIZE:
        raise ValueError("The saved policy does not match this environment's 7-input / 2-output policy.")

    model = PolicyNetwork()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    flat = checkpoint["flat_weights"].cpu().numpy().astype(np.float32, copy=True)
    return model, flat, checkpoint


def self_test():
    """Check that the NumPy and PyTorch forward passes agree."""
    torch.manual_seed(0)
    model = PolicyNetwork().eval()
    flat = flatten_weights(model)
    obs = np.linspace(0.0, 1.0, OBS_SIZE, dtype=np.float32)

    with torch.no_grad():
        expected = torch.clamp(model(torch.from_numpy(obs)), -1.0, 1.0).numpy()
    actual = numpy_forward(flat, obs)
    if not np.allclose(actual, expected, atol=1e-6):
        raise AssertionError("NumPy and PyTorch policy outputs do not match.")

    loaded = PolicyNetwork()
    load_flat_weights(loaded, flat)
    if not np.allclose(flatten_weights(loaded), flat):
        raise AssertionError("Flattening and loading weights did not round-trip.")

    print("Policy checks passed: network shape, flat weights, and NumPy forward pass.")


if __name__ == "__main__":
    self_test()
