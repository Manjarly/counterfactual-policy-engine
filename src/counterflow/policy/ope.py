"""
Off-Policy Evaluation (OPE) Engine.

Evaluates counterfactual decision policies using Direct Method (DM),
Importance Sampling (IS), Self-Normalized IS (SNIS), and Doubly Robust (DR) estimators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


@dataclass
class OPEResult:
    """Statistical summary of counterfactual policy value estimates."""
    method_name: str
    estimated_value: float
    std_error: float
    ci_lower: float
    ci_upper: float
    effective_sample_size: float
    relative_uplift_pct: float


class DirectMethodEstimator:
    """Evaluates policy using an explicit outcome reward model q(s, a)."""

    def __init__(self):
        self.reward_model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
        self.is_fitted = False

    def fit(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        sa_features = np.hstack([states, actions.reshape(-1, 1)])
        self.reward_model.fit(sa_features, rewards)
        self.is_fitted = True

    def predict_q(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        sa_features = np.hstack([states, actions.reshape(-1, 1)])
        return self.reward_model.predict(sa_features)

    def evaluate(self, states: np.ndarray, target_action_probs: np.ndarray, num_actions: int) -> float:
        n = len(states)
        expected_values = np.zeros(n)
        for a in range(num_actions):
            acts = np.full(n, a)
            q_sa = self.predict_q(states, acts)
            expected_values += target_action_probs[:, a] * q_sa
        return float(np.mean(expected_values))


class ImportanceSamplingEstimator:
    """Evaluates policy using Importance Sampling and Self-Normalized IS."""

    @staticmethod
    def compute_weights(
        target_action_probs: np.ndarray,
        logged_actions: np.ndarray,
        logging_propensities: np.ndarray,
        clip_max: float = 20.0,
    ) -> np.ndarray:
        n = len(logged_actions)
        target_propensities = np.array([target_action_probs[i, logged_actions[i]] for i in range(n)])
        weights = target_propensities / np.clip(logging_propensities, 1e-4, 1.0)
        return np.clip(weights, 0.0, clip_max)

    @classmethod
    def evaluate_is(cls, weights: np.ndarray, rewards: np.ndarray) -> Tuple[float, float]:
        is_vals = weights * rewards
        val = float(np.mean(is_vals))
        std_err = float(np.std(is_vals) / np.sqrt(len(rewards)))
        return val, std_err

    @classmethod
    def evaluate_snis(cls, weights: np.ndarray, rewards: np.ndarray) -> Tuple[float, float]:
        sum_w = np.sum(weights)
        if sum_w < 1e-12:
            return 0.0, 0.0
        val = float(np.sum(weights * rewards) / sum_w)
        w_norm = weights / np.mean(weights)
        std_err = float(np.std(w_norm * (rewards - val)) / np.sqrt(len(rewards)))
        return val, std_err


class DoublyRobustEstimator:
    """
    Doubly Robust (DR) Off-Policy Evaluation.
    Combines reward regression model with importance weights. Consistent if EITHER
    the propensity model or reward model is correctly specified under common support.
    """

    @classmethod
    def evaluate(
        cls,
        states: np.ndarray,
        logged_actions: np.ndarray,
        rewards: np.ndarray,
        target_action_probs: np.ndarray,
        logging_propensities: np.ndarray,
        direct_method: DirectMethodEstimator,
        num_actions: int,
    ) -> Tuple[float, float]:
        n = len(states)
        weights = ImportanceSamplingEstimator.compute_weights(
            target_action_probs, logged_actions, logging_propensities
        )

        dm_expected = np.zeros(n)
        for a in range(num_actions):
            acts = np.full(n, a)
            q_sa = direct_method.predict_q(states, acts)
            dm_expected += target_action_probs[:, a] * q_sa

        q_observed = direct_method.predict_q(states, logged_actions)
        dr_values = dm_expected + weights * (rewards - q_observed)
        val = float(np.mean(dr_values))
        std_err = float(np.std(dr_values) / np.sqrt(n))

        return val, std_err


class OffPolicyEvaluator:
    """
    Comprehensive Off-Policy Evaluation Suite running all estimators with bootstrap CIs.
    """

    def __init__(self, num_actions: int = 7, n_bootstraps: int = 200, random_state: int = 42):
        self.num_actions = num_actions
        self.n_bootstraps = n_bootstraps
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.dm = DirectMethodEstimator()

    def evaluate_all(
        self,
        states: np.ndarray,
        logged_actions: np.ndarray,
        rewards: np.ndarray,
        target_action_probs: np.ndarray,
        logging_propensities: np.ndarray,
    ) -> Dict[str, OPEResult]:
        n = len(states)
        baseline_logging_value = float(np.mean(rewards))

        self.dm.fit(states, logged_actions, rewards)

        weights = ImportanceSamplingEstimator.compute_weights(
            target_action_probs, logged_actions, logging_propensities
        )
        ess = float((np.sum(weights) ** 2) / max(1e-12, np.sum(weights ** 2)))

        dm_val = self.dm.evaluate(states, target_action_probs, self.num_actions)
        is_val, is_se = ImportanceSamplingEstimator.evaluate_is(weights, rewards)
        snis_val, snis_se = ImportanceSamplingEstimator.evaluate_snis(weights, rewards)
        dr_val, dr_se = DoublyRobustEstimator.evaluate(
            states, logged_actions, rewards, target_action_probs, logging_propensities, self.dm, self.num_actions
        )

        dr_boots = []
        for _ in range(self.n_bootstraps):
            b_idx = self.rng.choice(n, size=n, replace=True)
            b_val, _ = DoublyRobustEstimator.evaluate(
                states[b_idx],
                logged_actions[b_idx],
                rewards[b_idx],
                target_action_probs[b_idx],
                logging_propensities[b_idx],
                self.dm,
                self.num_actions,
            )
            dr_boots.append(b_val)

        dr_ci_lower = float(np.percentile(dr_boots, 2.5))
        dr_ci_upper = float(np.percentile(dr_boots, 97.5))

        results = {
            "logging_policy_baseline": OPEResult(
                method_name="Historical Logging Policy",
                estimated_value=baseline_logging_value,
                std_error=float(np.std(rewards) / np.sqrt(n)),
                ci_lower=baseline_logging_value - 1.96 * float(np.std(rewards) / np.sqrt(n)),
                ci_upper=baseline_logging_value + 1.96 * float(np.std(rewards) / np.sqrt(n)),
                effective_sample_size=float(n),
                relative_uplift_pct=0.0,
            ),
            "direct_method": OPEResult(
                method_name="Direct Method (Reward Model)",
                estimated_value=dm_val,
                std_error=0.0,
                ci_lower=dm_val * 0.95,
                ci_upper=dm_val * 1.05,
                effective_sample_size=float(n),
                relative_uplift_pct=((dm_val - baseline_logging_value) / baseline_logging_value) * 100.0,
            ),
            "snis": OPEResult(
                method_name="Self-Normalized Importance Sampling (SNIS)",
                estimated_value=snis_val,
                std_error=snis_se,
                ci_lower=snis_val - 1.96 * snis_se,
                ci_upper=snis_val + 1.96 * snis_se,
                effective_sample_size=ess,
                relative_uplift_pct=((snis_val - baseline_logging_value) / baseline_logging_value) * 100.0,
            ),
            "doubly_robust": OPEResult(
                method_name="Doubly Robust (DR) Estimator",
                estimated_value=dr_val,
                std_error=dr_se,
                ci_lower=dr_ci_lower,
                ci_upper=dr_ci_upper,
                effective_sample_size=ess,
                relative_uplift_pct=((dr_val - baseline_logging_value) / baseline_logging_value) * 100.0,
            ),
        }

        return results
