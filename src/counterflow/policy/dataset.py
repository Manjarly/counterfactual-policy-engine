"""
Offline Transition Datasets & Replay Buffers.

Structures historical marketplace trajectories with state vectors, action indices,
reward scalars, next states, and logging policy propensity scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


SURGE_ACTION_SPACE = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5]


@dataclass
class TransitionBatch:
    """A batch of offline transitions as PyTorch tensors."""
    states: torch.Tensor           # Shape (B, state_dim)
    actions: torch.Tensor          # Shape (B,) int64
    rewards: torch.Tensor          # Shape (B,) float32
    next_states: torch.Tensor      # Shape (B, state_dim)
    dones: torch.Tensor            # Shape (B,) float32
    propensities: torch.Tensor     # Shape (B,) float32 logging policy probabilities


class OfflineTransitionDataset(Dataset):
    """
    PyTorch Dataset for offline RL and contextual bandit optimization.
    """

    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        propensities: np.ndarray,
    ):
        self.states = torch.tensor(states, dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.long)
        self.rewards = torch.tensor(rewards, dtype=torch.float32)
        self.next_states = torch.tensor(next_states, dtype=torch.float32)
        self.dones = torch.tensor(dones, dtype=torch.float32)
        self.propensities = torch.tensor(propensities, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.propensities[idx],
        )

    def sample_batch(self, batch_size: int, rng: Optional[np.random.Generator] = None) -> TransitionBatch:
        generator = rng or np.random.default_rng()
        indices = generator.choice(len(self), size=batch_size, replace=False)
        return TransitionBatch(
            states=self.states[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_states=self.next_states[indices],
            dones=self.dones[indices],
            propensities=self.propensities[indices],
        )

    @classmethod
    def from_simulator_trajectories(
        cls,
        logged_trajectories: List[Dict[str, Any]],
        action_space: Optional[List[float]] = None,
    ) -> OfflineTransitionDataset:
        actions_list = action_space or SURGE_ACTION_SPACE

        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        propensities = []

        for row in logged_trajectories:
            t = row["timestep"]
            time_sin = math.sin(2.0 * math.pi * (t % 24) / 24.0)
            time_cos = math.cos(2.0 * math.pi * (t % 24) / 24.0)

            s = np.array([
                float(row["active_supply"]),
                float(row["pending_demand"]),
                float(row["supply_demand_ratio"]),
                time_sin,
                time_cos,
                float(row["user_price_sensitivity"]),
            ], dtype=np.float32)

            s_next = np.array([
                float(row["next_supply"]),
                float(row["pending_demand"]),
                float(row["supply_demand_ratio"]),
                time_sin,
                time_cos,
                float(row["user_price_sensitivity"]),
            ], dtype=np.float32)

            action_val = float(row["surge_action"])
            action_idx = int(np.argmin([abs(a - action_val) for a in actions_list]))

            states.append(s)
            actions.append(action_idx)
            rewards.append(float(row["reward"]))
            next_states.append(s_next)
            dones.append(0.0)
            propensities.append(max(0.01, min(0.99, float(row["logging_propensity"]))))

        return cls(
            states=np.array(states, dtype=np.float32),
            actions=np.array(actions, dtype=np.int64),
            rewards=np.array(rewards, dtype=np.float32),
            next_states=np.array(next_states, dtype=np.float32),
            dones=np.array(dones, dtype=np.float32),
            propensities=np.array(propensities, dtype=np.float32),
        )
