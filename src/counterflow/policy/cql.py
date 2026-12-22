"""
Conservative Q-Learning (CQL) for Offline Contextual Decision Making.

Penalizes out-of-distribution (OOD) action Q-values to mitigate extrapolation
overestimation in offline RL (theoretical expected-value lower bound holds under
tabular/exact backups and sufficiently large alpha; empirically validated via OPE).
learning from logged offline observational data.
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
class CQLConfig:
    """Hyperparameters for Conservative Q-Learning."""
    state_dim: int = 6
    action_dim: int = 7
    hidden_dim: int = 128
    learning_rate: float = 3e-4
    cql_alpha: float = 1.0
    gamma: float = 0.95
    tau: float = 0.005
    batch_size: int = 64
    num_epochs: int = 30
    device: str = "cpu"


class DiscreteQNetwork(nn.Module):
    """Deep Q-Network for discrete pricing and dispatch actions."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DiscreteActorCritic:
    """Encapsulates Twin Q-Networks and Target Networks."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128, device: str = "cpu"):
        self.device = torch.device(device)
        self.q1 = DiscreteQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.q2 = DiscreteQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).to(self.device)
        self.q2_target = copy.deepcopy(self.q2).to(self.device)

        for p in self.q1_target.parameters():
            p.requires_grad = False
        for p in self.q2_target.parameters():
            p.requires_grad = False


class ConservativeQLearner:
    """
    Offline Conservative Q-Learning agent with Twin-Q architecture.
    """

    def __init__(self, config: Optional[CQLConfig] = None):
        self.config = config or CQLConfig()
        self.device = torch.device(self.config.device)
        self.ac = DiscreteActorCritic(
            state_dim=self.config.state_dim,
            action_dim=self.config.action_dim,
            hidden_dim=self.config.hidden_dim,
            device=self.config.device,
        )
        self.optimizer = optim.Adam(
            list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()),
            lr=self.config.learning_rate,
            weight_decay=1e-4,
        )
        self.action_space = SURGE_ACTION_SPACE
        self.training_history: List[Dict[str, float]] = []

    def train_step(self, batch: TransitionBatch) -> Dict[str, float]:
        states = batch.states.to(self.device)
        actions = batch.actions.to(self.device)
        rewards = batch.rewards.to(self.device)
        next_states = batch.next_states.to(self.device)
        dones = batch.dones.to(self.device)

        with torch.no_grad():
            next_q1 = self.ac.q1_target(next_states)
            next_q2 = self.ac.q2_target(next_states)
            next_q_min = torch.min(next_q1, next_q2)
            next_v = next_q_min.max(dim=1)[0]
            q_target = rewards + self.config.gamma * next_v * (1.0 - dones)

        q1_all = self.ac.q1(states)
        q2_all = self.ac.q2(states)

        q1_pred = q1_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_pred = q2_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        td_loss1 = F.mse_loss(q1_pred, q_target)
        td_loss2 = F.mse_loss(q2_pred, q_target)
        bellman_loss = td_loss1 + td_loss2

        cql_loss1 = torch.logsumexp(q1_all, dim=1).mean() - q1_pred.mean()
        cql_loss2 = torch.logsumexp(q2_all, dim=1).mean() - q2_pred.mean()
        cql_penalty = self.config.cql_alpha * (cql_loss1 + cql_loss2)

        total_loss = bellman_loss + cql_penalty

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()), max_norm=5.0)
        self.optimizer.step()

        self._polyak_update(self.ac.q1, self.ac.q1_target, self.config.tau)
        self._polyak_update(self.ac.q2, self.ac.q2_target, self.config.tau)

        metrics = {
            "total_loss": float(total_loss.item()),
            "bellman_loss": float(bellman_loss.item()),
            "cql_penalty": float(cql_penalty.item()),
            "avg_q1": float(q1_pred.mean().item()),
            "avg_target": float(q_target.mean().item()),
        }
        return metrics

    def train_dataset(self, dataset: OfflineTransitionDataset) -> List[Dict[str, float]]:
        steps_per_epoch = max(1, len(dataset) // self.config.batch_size)
        history = []

        for epoch in range(self.config.num_epochs):
            epoch_metrics: Dict[str, List[float]] = {}
            for _ in range(steps_per_epoch):
                batch = dataset.sample_batch(self.config.batch_size)
                m = self.train_step(batch)
                for k, v in m.items():
                    epoch_metrics.setdefault(k, []).append(v)

            summary = {k: float(np.mean(vals)) for k, vals in epoch_metrics.items()}
            summary["epoch"] = epoch + 1
            history.append(summary)

        self.training_history = history
        return history

    def select_action(self, state: np.ndarray, deterministic: bool = True) -> Tuple[float, int, np.ndarray]:
        self.ac.q1.eval()
        with torch.no_grad():
            s_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q1 = self.ac.q1(s_tensor)
            q2 = self.ac.q2(s_tensor)
            q_min = torch.min(q1, q2).squeeze(0)

            probs = F.softmax(q_min / 0.5, dim=-1).cpu().numpy()

            if deterministic:
                action_idx = int(torch.argmax(q_min).item())
            else:
                action_idx = int(np.random.choice(len(self.action_space), p=probs))

            surge_multiplier = self.action_space[action_idx]

        return surge_multiplier, action_idx, probs

    def get_policy_action_probs(self, states: np.ndarray) -> np.ndarray:
        self.ac.q1.eval()
        with torch.no_grad():
            s_tensor = torch.tensor(states, dtype=torch.float32, device=self.device)
            q1 = self.ac.q1(s_tensor)
            q2 = self.ac.q2(s_tensor)
            q_min = torch.min(q1, q2)
            probs = F.softmax(q_min / 0.5, dim=-1).cpu().numpy()
        return probs

    @staticmethod
    def _polyak_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        for p, target_p in zip(source.parameters(), target.parameters()):
            target_p.data.copy_(tau * p.data + (1.0 - tau) * target_p.data)
