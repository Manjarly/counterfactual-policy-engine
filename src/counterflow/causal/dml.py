"""
Double Machine Learning (DML) for Causal Treatment-Effect Estimation.

Implements Robinson's transformation with Neyman-orthogonal score functions and
K-fold cross-fitting to isolate unconfounded price elasticity and heterogeneous treatment effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold


@dataclass
class DMLConfig:
    """Configuration for Double Machine Learning estimation."""
    n_splits: int = 5
    nuisance_model_y: str = "gradient_boosting"
    nuisance_model_t: str = "gradient_boosting"
    alpha: float = 0.05
    random_state: int = 42


@dataclass
class DMLResult:
    """Statistical summary of Double ML causal estimates."""
    ate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float
    t_stat: float
    sample_size: int
    r2_y_nuisance: float
    r2_t_nuisance: float
    heterogeneous_coefs: Optional[np.ndarray] = None
    feature_names: Optional[List[str]] = None

    def summary(self) -> str:
        sig = "***" if self.p_value < 0.001 else "**" if self.p_value < 0.01 else "*" if self.p_value < 0.05 else "n.s."
        return (
            f"===============================================================\n"
            f"          Double Machine Learning Causal Estimation            \n"
            f"===============================================================\n"
            f"Average Treatment Effect (ATE): {self.ate:.6f}\n"
            f"Standard Error:                 {self.std_error:.6f}\n"
            f"95% Confidence Interval:        [{self.ci_lower:.6f}, {self.ci_upper:.6f}]\n"
            f"t-statistic:                    {self.t_stat:.4f} (p = {self.p_value:.4e} {sig})\n"
            f"Sample Size (N):                {self.sample_size}\n"
            f"Nuisance R² (Outcome Y):        {self.r2_y_nuisance:.4f}\n"
            f"Nuisance R² (Treatment T):      {self.r2_t_nuisance:.4f}\n"
            f"==============================================================="
        )


class DoubleMLEstimator:
    """
    Neyman-Orthogonal Double Machine Learning (DML / Robinson Residualization) Estimator.
    """

    def __init__(self, config: Optional[DMLConfig] = None):
        self.config = config or DMLConfig()
        self.result_: Optional[DMLResult] = None
        self._hetero_model: Optional[Ridge] = None

    def _get_base_model(self, model_type: str) -> Any:
        if model_type == "gradient_boosting":
            return GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=self.config.random_state)
        elif model_type == "random_forest":
            return RandomForestRegressor(n_estimators=100, max_depth=5, random_state=self.config.random_state, n_jobs=-1)
        elif model_type == "ridge":
            return Ridge(alpha=1.0)
        return LinearRegression()

    def fit(
        self,
        y: np.ndarray,
        t: np.ndarray,
        w: np.ndarray,
        x: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> DMLResult:
        y = np.asarray(y, dtype=np.float64).ravel()
        t = np.asarray(t, dtype=np.float64).ravel()
        w = np.asarray(w, dtype=np.float64)
        if w.ndim == 1:
            w = w.reshape(-1, 1)

        n_samples = len(y)
        kf = KFold(n_splits=self.config.n_splits, shuffle=True, random_state=self.config.random_state)

        y_hat = np.zeros(n_samples, dtype=np.float64)
        t_hat = np.zeros(n_samples, dtype=np.float64)

        for train_idx, val_idx in kf.split(w):
            w_train, w_val = w[train_idx], w[val_idx]
            y_train = y[train_idx]
            t_train = t[train_idx]

            model_y = self._get_base_model(self.config.nuisance_model_y)
            model_y.fit(w_train, y_train)
            y_hat[val_idx] = model_y.predict(w_val)

            model_t = self._get_base_model(self.config.nuisance_model_t)
            model_t.fit(w_train, t_train)
            t_hat[val_idx] = model_t.predict(w_val)

        y_res = y - y_hat
        t_res = t - t_hat

        ss_tot_y = np.sum((y - np.mean(y)) ** 2)
        ss_res_y = np.sum(y_res ** 2)
        r2_y = 1.0 - (ss_res_y / ss_tot_y) if ss_tot_y > 0 else 0.0

        ss_tot_t = np.sum((t - np.mean(t)) ** 2)
        ss_res_t = np.sum(t_res ** 2)
        r2_t = 1.0 - (ss_res_t / ss_tot_t) if ss_tot_t > 0 else 0.0

        if x is not None:
            x = np.asarray(x, dtype=np.float64)
            if x.ndim == 1:
                x = x.reshape(-1, 1)
            
            x_inter = np.hstack([np.ones((n_samples, 1)), x])
            tx_design = t_res[:, np.newaxis] * x_inter

            self._hetero_model = Ridge(alpha=1e-3, fit_intercept=False)
            self._hetero_model.fit(tx_design, y_res)
            hetero_coefs = self._hetero_model.coef_
            ate = float(hetero_coefs[0])
        else:
            denom = np.sum(t_res ** 2)
            if denom < 1e-12:
                ate = 0.0
            else:
                ate = float(np.sum(t_res * y_res) / denom)
            hetero_coefs = None

        eps = y_res - ate * t_res
        j_factor = np.mean(t_res ** 2)
        if j_factor < 1e-12:
            j_factor = 1e-12

        psi = (eps * t_res) / j_factor
        var_ate = np.mean(psi ** 2) / n_samples
        std_err = float(np.sqrt(max(1e-12, var_ate)))

        z_crit = stats.norm.ppf(1.0 - self.config.alpha / 2.0)
        ci_lower = ate - z_crit * std_err
        ci_upper = ate + z_crit * std_err
        t_stat = ate / std_err
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))

        self.result_ = DMLResult(
            ate=ate,
            std_error=std_err,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            p_value=p_val,
            t_stat=t_stat,
            sample_size=n_samples,
            r2_y_nuisance=float(r2_y),
            r2_t_nuisance=float(r2_t),
            heterogeneous_coefs=hetero_coefs,
            feature_names=feature_names,
        )

        return self.result_

    def predict_cate(self, x: np.ndarray) -> np.ndarray:
        if self._hetero_model is None or self.result_ is None:
            raise ValueError("Model must be fitted with X features before predicting CATE.")
        
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        
        x_inter = np.hstack([np.ones((len(x), 1)), x])
        return np.dot(x_inter, self.result_.heterogeneous_coefs)
