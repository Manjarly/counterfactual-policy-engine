"""
Unit tests for Offline RL algorithms (CQL and IQL).
"""

import numpy as np
import pytest
import torch

from counterflow.policy.cql import ConservativeQLearner, CQLConfig
from counterflow.policy.dataset import OfflineTransitionDataset, SURGE_ACTION_SPACE
from counterflow.policy.iql import ImplicitQLearner, IQLConfig


@pytest.fixture
def dummy_offline_dataset():
    rng = np.random.default_rng(42)
    n = 200
    states = rng.normal(0, 1, size=(n, 6)).astype(np.float32)
    actions = rng.integers(0, len(SURGE_ACTION_SPACE), size=n)
    rewards = rng.uniform(5.0, 25.0, size=n).astype(np.float32)
    next_states = rng.normal(0, 1, size=(n, 6)).astype(np.float32)
    dones = np.zeros(n, dtype=np.float32)
    propensities = rng.uniform(0.1, 0.9, size=n).astype(np.float32)
    
    return OfflineTransitionDataset(
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        dones=dones,
        propensities=propensities,
    )


def test_cql_training_step(dummy_offline_dataset):
    config = CQLConfig(state_dim=6, action_dim=7, hidden_dim=32, batch_size=32, num_epochs=2)
    cql = ConservativeQLearner(config)
    
    batch = dummy_offline_dataset.sample_batch(32)
    metrics = cql.train_step(batch)
    
    assert "total_loss" in metrics
    assert "bellman_loss" in metrics
    assert "cql_penalty" in metrics
    assert not np.isnan(metrics["total_loss"])


def test_cql_action_selection(dummy_offline_dataset):
    config = CQLConfig(state_dim=6, action_dim=7, hidden_dim=32)
    cql = ConservativeQLearner(config)
    
    s = dummy_offline_dataset.states[0].numpy()
    surge, act_idx, probs = cql.select_action(s, deterministic=True)
    
    assert surge in SURGE_ACTION_SPACE
    assert 0 <= act_idx < len(SURGE_ACTION_SPACE)
    assert len(probs) == len(SURGE_ACTION_SPACE)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-4)


def test_iql_training(dummy_offline_dataset):
    config = IQLConfig(state_dim=6, action_dim=7, hidden_dim=32, batch_size=32, num_epochs=2)
    iql = ImplicitQLearner(config)
    
    history = iql.train_dataset(dummy_offline_dataset)
    assert len(history) == 2
    assert "v_loss" in history[0]
    assert "q_loss" in history[0]
