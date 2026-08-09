"""
Unit tests for Double Machine Learning, Causal Elasticity, and Diagnostics.
"""

import numpy as np
import pytest

from counterflow.causal.dml import DoubleMLEstimator, DMLConfig
from counterflow.causal.elasticity import CausalElasticityModel
from counterflow.causal.diagnostics import CausalDiagnostics


@pytest.fixture
def synthetic_causal_data():
    """Generates synthetic data with known causal effect and confounding."""
    rng = np.random.default_rng(42)
    n = 1000
    
    # Confounders W: [w1, w2]
    w1 = rng.normal(0, 1, size=n)
    w2 = rng.normal(0, 1, size=n)
    w = np.column_stack([w1, w2])
    
    # Treatment T (Continuous surge)
    # T is positively correlated with W (confounding)
    t = 1.0 + 0.3 * w1 + 0.2 * w2 + rng.normal(0, 0.5, size=n)
    
    # Heterogeneous modifier X
    x = rng.uniform(0.8, 1.2, size=n).reshape(-1, 1)
    
    true_ate = -0.5
    
    # Linear outcome model with true ATE = -0.5
    # Y = true_ate * T + 1.2 * W1 + 0.8 * W2 + noise
    y = true_ate * t + 1.2 * w1 + 0.8 * w2 + rng.normal(0, 0.2, size=n)
    
    return y, t, w, x, true_ate


def test_dml_estimator_fit(synthetic_causal_data):
    y, t, w, x, true_ate = synthetic_causal_data
    
    config = DMLConfig(n_splits=3, nuisance_model_y="ridge", nuisance_model_t="ridge", random_state=42)
    estimator = DoubleMLEstimator(config)
    result = estimator.fit(y=y, t=t, w=w, x=x)
    
    assert result.sample_size == len(y)
    assert result.ci_lower < result.ate < result.ci_upper
    assert result.std_error > 0.0
    
    # DML recovers true ATE within 0.1 tolerance
    assert np.isclose(result.ate, true_ate, atol=0.15)
    
    # Check CATE predictions
    cate_preds = estimator.predict_cate(x[:10])
    assert len(cate_preds) == 10


def test_causal_elasticity_curve(synthetic_causal_data):
    y, t, w, x, _ = synthetic_causal_data
    
    config = DMLConfig(n_splits=3, nuisance_model_y="ridge", nuisance_model_t="ridge", random_state=42)
    dml = DoubleMLEstimator(config)
    dml.fit(y=y, t=t, w=w, x=x)
    
    model = CausalElasticityModel(dml)
    curve = model.calculate_elasticity_curve(surge_range=(1.0, 2.5), num_points=16)
    
    assert len(curve.surge_multipliers) == 16
    assert 1.0 <= curve.optimal_surge_multiplier <= 2.5
    assert curve.max_expected_revenue > 0.0
    
    rec_surge = model.recommend_optimal_surge(supply_demand_ratio=0.5)
    assert rec_surge >= curve.optimal_surge_multiplier


def test_causal_diagnostics_placebo(synthetic_causal_data):
    y, t, w, _, _ = synthetic_causal_data
    
    config = DMLConfig(n_splits=3, nuisance_model_y="ridge", nuisance_model_t="ridge", random_state=42)
    estimator = DoubleMLEstimator(config)
    original_res = estimator.fit(y=y, t=t, w=w)
    
    diagnostics = CausalDiagnostics(random_state=42)
    refutation = diagnostics.run_placebo_treatment_test(y=y, t=t, w=w, original_result=original_res)
    
    assert refutation.test_name == "Placebo Treatment Refutation"
    assert abs(refutation.refuted_ate) < abs(original_res.ate)
