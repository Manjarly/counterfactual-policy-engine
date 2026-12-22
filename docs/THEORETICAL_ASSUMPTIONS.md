# Theoretical Assumptions vs. Empirical Reality

This document explicitly separates the **asymptotic theoretical guarantees** of the estimators used in `Counterflow` from the **finite-sample / neural assumptions** required in practical marketplace deployments.

## 1. Conservative Q-Learning (CQL)
- **Theory (Kumar et al., 2020, Theorems 3.1–3.2):** Under tabular / exact Bellman backups, exact knowledge of the behavior distribution $\hat{\pi}_\beta$, and a regularization weight $\alpha$ strictly larger than finite-sample concentration error, CQL guarantees that the **expected value** $\mathbb{E}_{a \sim \pi}[Q(s, a)] \le V^\pi(s)$ lower-bounds the true policy value.
- **Practical Caveats:**
  - The bound is in **expectation over $\pi$**, not pointwise for every $(s, a)$ pair.
  - With neural function approximation and mini-batch SGD, the exact Bellman backup assumption does not hold; $\alpha$ is a hyperparameter trading off conservatism vs. under-performance and must be validated empirically via OPE.

## 2. Robinson Double Machine Learning (DML)
- **Theory (Chernozhukov et al., 2018):** Cross-fitted Neyman-orthogonal residualization ($\tilde{Y} = Y - \hat{\ell}(W)$, $\tilde{T} = T - \hat{m}(W)$) achieves $\sqrt{N}$-consistency and asymptotic normality when nuisance models converge faster than $o(N^{-1/4})$ in RMSE.
- **Identification Assumptions:**
  1. **Conditional Ignorability (Unconfoundedness):** $Y(t) \perp T \mid W$ — all confounders driving both pricing and demand are observed in $W$.
  2. **Overlap / Positivity:** $\text{Var}(T \mid W) > 0$ — sufficient exogenous price variation conditional on covariates.
  3. **SUTVA (No Interference):** In real spatio-temporal marketplaces, price changes in hexagon $h$ can spill over demand/supply into neighboring hexagons $h'$. Modeling spatial interference requires cluster-level randomization or graph/exposure-mapping extensions.

## 3. Doubly Robust OPE (DR-OPE) & SNIS
- **Common Support:** Requires $\pi(a \mid s) > 0 \implies \pi_0(a \mid s) > 0$; zero-support actions cannot be evaluated without extrapolation.
- **Single-Step vs. Sequential Horizon:** The single-step DR estimator evaluates immediate rewards (contextual bandit regime). Long-horizon MDP evaluation requires step-wise / trajectory DR (Jiang & Li, 2016) or fitted Q-evaluation (FQE).
- **SNIS Bias-Variance Trade-Off:** Self-Normalized Importance Sampling is consistent (asymptotically unbiased) and bounded, at the cost of small finite-sample bias.

## 4. Revenue vs. Fulfillment Pareto Trade-Off
In the simulated 3-way benchmark, Causal-RL increases short-term revenue by **+103.5%** (`$97,380 → $198,185`) while lowering fulfillment rate from **36.9% → 29.4%**. In production marketplaces (Uber, DoorDash, Netflix), pricing policies must pair revenue objectives with **fulfillment-rate / long-term LTV churn guardrails** (e.g., constrained Lagrangian optimization).
