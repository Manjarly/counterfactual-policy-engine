"""
Unit tests for Off-Policy Evaluation (Doubly Robust, SNIS, Direct Method).
"""

import numpy as np
import pytest

from counterflow.policy.ope import (
    DirectMethodEstimator,
    ImportanceSamplingEstimator,
    DoublyRobustEstimator,
    OffPolicyEvaluator,
)


def test_ope_suite():
    rng = np.random.default_rng(42)
    n = 300
    num_actions = 7
    
    states = rng.normal(0, 1, size=(n, 6))
    logged_actions = rng.integers(0, num_actions, size=n)
    rewards = rng.uniform(5.0, 30.0, size=n)
    logging_propensities = rng.uniform(0.1, 0.8, size=n)
    
    # Target policy action distribution
    target_logits = rng.normal(0, 1, size=(n, num_actions))
    exp_logits = np.exp(target_logits - np.max(target_logits, axis=1, keepdims=True))
    target_action_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    evaluator = OffPolicyEvaluator(num_actions=num_actions, n_bootstraps=50, random_state=42)
    results = evaluator.evaluate_all(
        states=states,
        logged_actions=logged_actions,
        rewards=rewards,
        target_action_probs=target_action_probs,
        logging_propensities=logging_propensities,
    )
    
    assert "logging_policy_baseline" in results
    assert "direct_method" in results
    assert "snis" in results
    assert "doubly_robust" in results
    
    dr = results["doubly_robust"]
    assert dr.estimated_value > 0.0
    assert dr.ci_lower <= dr.estimated_value <= dr.ci_upper
    assert dr.effective_sample_size > 0.0
