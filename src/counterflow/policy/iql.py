"""
Implicit Q-Learning (IQL) for Offline Value Estimation and Policy Extraction.

Uses asymmetric expectile regression to avoid querying out-of-sample actions entirely.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from counterflow.policy.dataset import OfflineTransitionDataset, TransitionBatch, SURGE_ACTION_SPACE


@dataclass
class IQLConfig:
    """Hyperparameters for Implicit Q-Learning."""
    state_dim: int = 6
    action_dim: int = 7
    hidden_dim: int = 128
    learning_rate: float = 3e-4
    expectile: float = 0.7
    temperature: float = 3.0
    gamma: float = 0.95
    tau: float = 0.005
    batch_size: int = 64
    num_epochs: int = 25
    device: str = "cpu"


class ValueNetwork(nn.Module):
    """State Value Network V(s)."""
    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


def expectile_loss(diff: torch.Tensor, expectile: float = 0.7) -> torch.Tensor:
    """Asymmetric expectile loss L_2^tau(u) = |tau - I(u < 0)| * u^2."""
    weight = torch.where(diff > 0, expectile, (1.0 - expectile))
    return torch.mean(weight * (diff ** 2))


class ImplicitQLearner:
    """
    Implicit Q-Learning agent with expectile regression for non-conservative Q-learning.
    """

    def __init__(self, config: Optional[IQLConfig] = None):
        self.config = config or IQLConfig()
        self.device = torch.device(self.config.device)
        self.action_space = SURGE_ACTION_SPACE

        self.v_net = ValueNetwork(self.config.state_dim, self.config.hidden_dim).to(self.device)
        self.q_net = nn.Sequential(
            nn.Linear(self.config.state_dim, self.config.hidden_dim),
            nn.LayerNorm(self.config.hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(self.config.hidden_dim, self.config.action_dim),
        ).to(self.device)
        self.q_target = copy.deepcopy(self.q_net).to(self.device)

        self.v_optimizer = optim.Adam(self.v_net.parameters(), lr=self.config.learning_rate)
        self.q_optimizer = optim.Adam(self.q_net.parameters(), lr=self.config.learning_rate)

    def train_step(self, batch: TransitionBatch) -> Dict[str, float]:
        states = batch.states.to(self.device)
        actions = batch.actions.to(self.device)
        rewards = batch.rewards.to(self.device)
        next_states = batch.next_states.to(self.device)
        dones = batch.dones.to(self.device)

        with torch.no_grad():
            q_all = self.q_target(states)
            q_act = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        v_pred = self.v_net(states)
        v_loss = expectile_loss(q_act - v_pred, self.config.expectile)

        self.v_optimizer.zero_grad()
        v_loss.backward()
        self.v_optimizer.step()

        with torch.no_grad():
            next_v = self.v_net(next_states)
            q_target = rewards + self.config.gamma * next_v * (1.0 - dones)

        q_pred_all = self.q_net(states)
        q_pred_act = q_pred_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        q_loss = F.mse_loss(q_pred_act, q_target)

        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

        for p, target_p in zip(self.q_net.parameters(), self.q_target.parameters()):
            target_p.data.copy_(self.config.tau * p.data + (1.0 - self.config.tau) * target_p.data)

        return {
            "v_loss": float(v_loss.item()),
            "q_loss": float(q_loss.item()),
            "avg_v": float(v_pred.mean().item()),
            "avg_q": float(q_pred_act.mean().item()),
        }

    def train_dataset(self, dataset: OfflineTransitionDataset) -> List[Dict[str, float]]:
        steps_per_epoch = max(1, len(dataset) // self.config.batch_size)
        history = []
        for epoch in range(self.config.num_epochs):
            metrics_list = []
            for _ in range(steps_per_epoch):
                batch = dataset.sample_batch(self.config.batch_size)
                m = self.train_step(batch)
                metrics_list.append(m)

            avg_m = {k: float(np.mean([x[k] for x in metrics_list])) for k in metrics_list[0]}
            avg_m["epoch"] = epoch + 1
            history.append(avg_m)
        return history
