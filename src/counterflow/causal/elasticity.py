"""
Causal Elasticity and Revenue Curve Optimizer.

Translates unconfounded Double ML treatment effects into price elasticity curves,
conversion probability schedules, and revenue-maximizing surge multipliers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from counterflow.causal.dml import DoubleMLEstimator, DMLResult


@dataclass
class ElasticityCurve:
    """Represents price elasticity and expected revenue across price multipliers."""
    surge_multipliers: np.ndarray
    predicted_conversion_rates: np.ndarray
    predicted_expected_revenues: np.ndarray
    point_elasticities: np.ndarray
    optimal_surge_multiplier: float
    max_expected_revenue: float


class CausalElasticityModel:
    """
    Computes causal price elasticity and derives optimal dynamic pricing policies
    unbiased by confounding market shocks.
    """

    def __init__(self, dml_estimator: Optional[DoubleMLEstimator] = None, default_ate: float = -0.065):
        self.dml = dml_estimator or DoubleMLEstimator()
        self.default_ate = default_ate
        self.base_conversion_rate: float = 0.75
        self.base_fare: float = 15.0

    def fit_from_data(
        self,
        conversions: np.ndarray,
        surge_prices: np.ndarray,
        confounders: np.ndarray,
        user_features: Optional[np.ndarray] = None,
        base_fare: float = 15.0,
    ) -> DMLResult:
        self.base_fare = base_fare
        self.base_conversion_rate = float(np.mean(conversions))
        return self.dml.fit(
            y=conversions,
            t=surge_prices,
            w=confounders,
            x=user_features,
        )

    def calculate_elasticity_curve(
        self,
        user_feature_x: Optional[np.ndarray] = None,
        surge_range: Tuple[float, float] = (1.0, 2.5),
        num_points: int = 31,
    ) -> ElasticityCurve:
        surges = np.linspace(surge_range[0], surge_range[1], num_points)

        if self.dml.result_ is not None:
            if user_feature_x is not None:
                tau = float(np.mean(self.dml.predict_cate(user_feature_x)))
            else:
                tau = self.dml.result_.ate
        else:
            tau = self.default_ate
            if user_feature_x is not None:
                tau *= float(np.mean(user_feature_x))

        conv_rates = np.clip(
            self.base_conversion_rate + tau * (surges - 1.0) * 8.0,
            0.05,
            0.98,
        )

        expected_revenues = surges * self.base_fare * conv_rates
        point_elasticities = (tau / conv_rates) * surges

        opt_idx = int(np.argmax(expected_revenues))
        opt_surge = float(surges[opt_idx])
        max_rev = float(expected_revenues[opt_idx])

        return ElasticityCurve(
            surge_multipliers=surges,
            predicted_conversion_rates=conv_rates,
            predicted_expected_revenues=expected_revenues,
            point_elasticities=point_elasticities,
            optimal_surge_multiplier=opt_surge,
            max_expected_revenue=max_rev,
        )

    def recommend_optimal_surge(
        self,
        user_feature_x: Optional[np.ndarray] = None,
        supply_demand_ratio: float = 1.0,
    ) -> float:
        curve = self.calculate_elasticity_curve(user_feature_x=user_feature_x)
        base_opt_surge = curve.optimal_surge_multiplier

        if supply_demand_ratio < 0.8:
            capacity_adj = min(0.6, 0.3 * (1.0 - supply_demand_ratio))
            recommended = base_opt_surge + capacity_adj
        elif supply_demand_ratio > 1.5:
            capacity_adj = min(0.3, 0.15 * (supply_demand_ratio - 1.0))
            recommended = max(1.0, base_opt_surge - capacity_adj)
        else:
            recommended = base_opt_surge

        return round(recommended, 2)
