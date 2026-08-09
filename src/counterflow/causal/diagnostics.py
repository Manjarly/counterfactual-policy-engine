"""
Causal Diagnostics, Sensitivity Refutations & Common Support Analysis.

Provides rigorous validation suites for unconfoundedness, placebo tests,
positivity overlap, and spatial spillover (SUTVA) robustness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from counterflow.causal.dml import DoubleMLEstimator, DMLConfig, DMLResult


@dataclass
class RefutationResult:
    """Statistical summary of a causal refutation test."""
    test_name: str
    original_ate: float
    refuted_ate: float
    std_error: float
    p_value: float
    is_passed: bool
    interpretation: str


@dataclass
class CommonSupportReport:
    """Report on positivity overlap and propensity score distributions."""
    min_propensity: float
    max_propensity: float
    fraction_trimmed: float
    overlap_violation_count: int
    is_valid_support: bool
    summary: str


class CausalDiagnostics:
    """
    Diagnostic suite verifying key causal identification assumptions
    (Unconfoundedness, Positivity, SUTVA).
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def run_placebo_treatment_test(
        self,
        y: np.ndarray,
        t: np.ndarray,
        w: np.ndarray,
        original_result: DMLResult,
    ) -> RefutationResult:
        n_samples = len(y)
        placebo_t = self.rng.permutation(t)

        estimator = DoubleMLEstimator(DMLConfig(random_state=self.random_state))
        placebo_res = estimator.fit(y=y, t=placebo_t, w=w)

        is_passed = bool(abs(placebo_res.t_stat) < 1.96 or placebo_res.p_value > 0.05)
        interpretation = (
            "PASSED: Placebo treatment effect is statistically zero, confirming no spurious signal."
            if is_passed
            else "FAILED: Non-zero placebo effect detected, indicating potential unmodeled confounding."
        )

        return RefutationResult(
            test_name="Placebo Treatment Refutation",
            original_ate=original_result.ate,
            refuted_ate=placebo_res.ate,
            std_error=placebo_res.std_error,
            p_value=placebo_res.p_value,
            is_passed=is_passed,
            interpretation=interpretation,
        )

    def run_random_confounder_test(
        self,
        y: np.ndarray,
        t: np.ndarray,
        w: np.ndarray,
        original_result: DMLResult,
    ) -> RefutationResult:
        n_samples = len(y)
        noise_confounder = self.rng.normal(0, 1, size=(n_samples, 1))
        w_augmented = np.hstack([w if w.ndim > 1 else w.reshape(-1, 1), noise_confounder])

        estimator = DoubleMLEstimator(DMLConfig(random_state=self.random_state))
        aug_res = estimator.fit(y=y, t=t, w=w_augmented)

        pct_change = abs(aug_res.ate - original_result.ate) / max(1e-6, abs(original_result.ate))
        is_passed = bool(pct_change < 0.15)
        interpretation = (
            f"PASSED: ATE shifted by {pct_change*100:.2f}%, demonstrating stability to added noise features."
            if is_passed
            else f"FAILED: ATE shifted substantially ({pct_change*100:.2f}%), indicating high variance."
        )

        return RefutationResult(
            test_name="Random Confounder Robustness",
            original_ate=original_result.ate,
            refuted_ate=aug_res.ate,
            std_error=aug_res.std_error,
            p_value=aug_res.p_value,
            is_passed=is_passed,
            interpretation=interpretation,
        )

    def check_common_support(
        self,
        propensity_scores: np.ndarray,
        trim_bounds: Tuple[float, float] = (0.01, 0.99),
    ) -> CommonSupportReport:
        p = np.asarray(propensity_scores)
        min_p = float(np.min(p))
        max_p = float(np.max(p))

        violations = np.sum((p < trim_bounds[0]) | (p > trim_bounds[1]))
        fraction_trimmed = float(violations / len(p))
        is_valid = fraction_trimmed < 0.05

        summary = (
            f"Common Support Positivity: Propensity range [{min_p:.4f}, {max_p:.4f}]. "
            f"Violations outside {trim_bounds}: {fraction_trimmed*100:.2f}%."
        )

        return CommonSupportReport(
            min_propensity=min_p,
            max_propensity=max_p,
            fraction_trimmed=fraction_trimmed,
            overlap_violation_count=int(violations),
            is_valid_support=is_valid,
            summary=summary,
        )

    def check_spatial_sutva_spillover(
        self,
        hex_ids: List[str],
        residuals: np.ndarray,
        neighbor_map: Dict[str, List[str]],
    ) -> Dict[str, float]:
        hex_res_map: Dict[str, List[float]] = {}
        for h, r in zip(hex_ids, residuals):
            hex_res_map.setdefault(h, []).append(float(r))

        unique_hexes = list(hex_res_map.keys())
        mean_res = np.array([np.mean(hex_res_map[h]) for h in unique_hexes])
        z = mean_res - np.mean(mean_res)
        n = len(unique_hexes)

        num_links = 0
        numerator = 0.0
        for i, h_i in enumerate(unique_hexes):
            neighbors = neighbor_map.get(h_i, [])
            for j, h_j in enumerate(unique_hexes):
                if h_j in neighbors:
                    numerator += z[i] * z[j]
                    num_links += 1

        denom = np.sum(z ** 2)
        morans_i = float((n / max(1, num_links)) * (numerator / max(1e-12, denom)))

        return {
            "morans_i_spatial_autocorrelation": morans_i,
            "spatial_links_evaluated": num_links,
            "sutva_independence_preserved": bool(abs(morans_i) < 0.25),
        }
