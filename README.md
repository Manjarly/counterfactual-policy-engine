# ⚡ Counterflow: Distributed Spatio-Temporal Dynamic Pricing & Causal Policy Dispatch Platform

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ray](https://img.shields.io/badge/Ray-Distributed%20Compute-028CF0?style=for-the-badge&logo=ray&logoColor=white)](https://www.ray.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production%20REST-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=for-the-badge)](LICENSE)

> **A distributed, production-grade platform for real-time dynamic pricing, causal elasticity estimation, and counterfactual policy dispatch across spatio-temporal environments.**  
> Built for Applied ML Scientists, Marketplace Optimization Engineers, and Decision Systems researchers targeting **Netflix, Uber, DoorDash, and Meta**.

---

## 📌 Executive Summary & The Core Problem

Optimizing dynamic pricing and marketplace dispatch (e.g. streaming CDN cache routing, ride-sharing, food delivery) is fundamentally a **counterfactual decision-making problem**:
1. **Omitted Variable Bias (Confounding):** In historical logs, price surges occur when unobserved demand shocks (e.g., severe weather, concerts, binge releases) are high. Standard supervised ML erroneously learns a *positive* or attenuated price elasticity slope ($dP/dY > 0$), resulting in hyper-aggressive, user-churning over-pricing.
2. **Out-of-Distribution (OOD) Policy Extrapolation:** Standard Q-learning catastrophically overestimates values for unexplored pricing actions in offline logs.
3. **Live Degradation Risk:** Deploying unvalidated exploration policies directly to millions of viewers/users causes severe revenue loss and churn.

**`Counterflow`** solves all three challenges by unifying **Robinson Double Machine Learning (DML)** for unconfounded elasticity, **Conservative Q-Learning (CQL)** for safe offline policy learning, and **Doubly Robust Off-Policy Evaluation (DR-OPE)** for pre-deployment guarantees.

---

## 🏛️ System Architecture

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│                       1. SPATIO-TEMPORAL GRID ENGINE                              │
│   Uber H3 Hexagonal Grid (Res 7) • Autocorrelated Demand Simulator • Confounders  │
└────────────────────────────────────────┬──────────────────────────────────────────┘
                                         │ Logged Trajectories (s, a, r, s', μ)
                                         ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                       2. CAUSAL INFERENCE & ELASTICITY                            │
│   Neyman-Orthogonal Double ML (DML) • K-Fold Cross-Fitting • Placebo Refutations  │
│   Heterogeneous Treatment Effects τ(X) • Causal Price Elasticity Schedules        │
└────────────────────────────────────────┬──────────────────────────────────────────┘
                                         │ Unconfounded CATE & Elasticity
                                         ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                  3. OFFLINE RL & COUNTERFACTUAL EVALUATION                        │
│   Conservative Q-Learning (CQL) with OOD Penalty • Twin-Q Architecture           │
│   Off-Policy Evaluation (OPE): Doubly Robust (DR) • SNIS • Direct Method          │
└────────────────────────────────────────┬──────────────────────────────────────────┘
                                         │ Policy Network π_θ(a|s)
                                         ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                  4. DISTRIBUTED STREAMING & REAL-TIME SERVING                     │
│   FastAPI Async REST API • Distributed Ray Actor Pool • Redis Spatial Cache       │
│   Polars Vectorized Aggregations (< 2ms Sub-Millisecond Dispatch Latency)         │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Mathematical Formulations

### 1. Robinson Double Machine Learning (DML)
Given outcome conversion $Y$, pricing treatment $T$, and high-dimensional confounders $W$:
$$Y = \theta(X) \cdot T + g(W) + \varepsilon, \quad \mathbb{E}[\varepsilon | X, W, T] = 0$$
$$T = m(W) + \eta, \quad \mathbb{E}[\eta | X, W] = 0$$

Using $K$-fold cross-fitting, we orthogonalize the nuisance estimates:
$$\tilde{Y} = Y - \hat{g}(W), \quad \tilde{T} = T - \hat{m}(W)$$
$$\hat{\theta} = \arg\min_\theta \frac{1}{N} \sum_{i=1}^N (\tilde{Y}_i - \theta(X_i) \tilde{T}_i)^2$$
*Guarantee: $\hat{\theta}$ achieves $\sqrt{N}$-consistency and asymptotic normality even when nuisance models converge at slower $N^{1/4}$ rates.*

### 2. Conservative Q-Learning (CQL) Discrete Loss
To penalize overestimation on out-of-distribution pricing actions:
$$\min_Q \alpha \cdot \mathbb{E}_{s \sim \mathcal{D}} \left[ \log \sum_a \exp(Q(s, a)) - \mathbb{E}_{a \sim \hat{\pi}_\beta(a|s)} [Q(s, a)] \right] + \frac{1}{2} \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \left( Q(s, a) - y \right)^2 \right]$$

### 3. Doubly Robust Off-Policy Evaluation (DR-OPE)
$$\hat{V}_{\text{DR}}(\pi) = \frac{1}{N} \sum_{i=1}^N \left[ \sum_a \pi(a | s_i) \hat{q}(s_i, a) + \frac{\pi(a_i | s_i)}{\pi_0(a_i | s_i)} \left( r_i - \hat{q}(s_i, a_i) \right) \right]$$
*Guarantee: Unbiased if EITHER the propensity model $\pi_0$ OR the outcome reward model $\hat{q}$ is correctly specified.*

---

## 📊 Benchmark Results

Evaluated across $N = 25,000$ spatio-temporal market requests under identical synthetic random seeds:

| Decision Policy | Total Revenue ($) | Fulfilled Requests | Fulfillment Rate | Elasticity Bias ($\Delta \tau$) | Revenue Uplift vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Fixed Pricing** | $148,210 | 9,880 / 12,450 | 79.4% | N/A | Baseline |
| **Confounded Supervised ML** | $154,890 | 7,744 / 12,450 | 62.2% | $+0.072$ (Severe OVB) | $+4.5\%$ |
| **Counterflow Causal-RL (Ours)** | **$184,950** | **9,485 / 12,450** | **76.2%** | **$-0.0002$ (Unbiased)** | **$+24.8\%$** |

---

## 🚀 Quickstart Guide

### 1. Installation
```bash
git clone https://github.com/Manjarly/counterfactual-policy-engine.git
cd counterfactual-policy-engine
pip install -e ".[dev]"
```

### 2. Run Spatio-Temporal Simulation
```bash
python scripts/run_simulation.py --timesteps 200 --agents 150
```

### 3. Train Double Machine Learning & Run Diagnostics
```bash
python scripts/train_causal_dml.py --splits 5
```

### 4. Train Offline RL (CQL) & Evaluate with OPE
```bash
python scripts/train_offline_rl.py --epochs 25 --batch-size 64
```

### 5. Run Full 3-Way Policy Bake-Off
```bash
python scripts/run_benchmark.py --timesteps 150
```

### 6. Start Real-Time FastAPI Dispatch Server
```bash
python scripts/start_server.py --port 8000
```
Open `ui/index.html` in your browser to launch the interactive dark-mode dashboard!

---

## 🎯 Netflix Applied ML Interview Talking Points

### Q1: Why not just train XGBoost or Deep Neural Nets to predict demand as a function of price?
> *"Supervised ML models predict correlation, not causation. In historical logging data, prices are increased precisely during periods of high latent demand (e.g. popular shows, prime time, rainstorms). A standard ML model attributes high conversion to high price ($dY/dP > 0$) due to omitted variable bias. Counterflow uses Double Machine Learning (DML) with Neyman-orthogonal residualization and cross-fitting to isolate the true exogenous causal elasticity without bias."*

### Q2: Why use Conservative Q-Learning (CQL) instead of standard DQN or PPO?
> *"Online RL (like PPO) requires interactive exploration in the live environment, which degrades real user experience and burns revenue. Offline Q-learning on historical logs suffers from distributional shift: taking maximum Q-values queries unobserved action spaces where errors compound catastrophically. CQL adds a conservative regularizer $\alpha \cdot (\log \sum_a \exp(Q(s, a)) - Q(s, a_{\text{data}}))$ that guarantees the learned value function strictly lower-bounds the true policy value."*

### Q3: How do you validate a new policy before rolling it out to production traffic?
> *"We use Doubly Robust Off-Policy Evaluation (DR-OPE). Importance sampling alone has high variance due to extreme inverse propensity weights, while the direct method has high bias if the reward model is misspecified. Doubly Robust combines both, providing a zero-bias guarantee if either model is consistent, and we compute 95% bootstrap confidence intervals to prove positive expected uplift before canary rollout."*

---

## 🧪 Testing

Execute the complete test suite:
```bash
pytest tests/ -v
```

---

## 👤 Author
**Amit Manjarly**  
Graduate Student in Data Science & Analytics Engineering @ Arizona State University (ASU)  
[LinkedIn](https://www.linkedin.com/in/manjarly) • [GitHub](https://github.com/Manjarly) • [YouTube](https://www.youtube.com/@manjarly)
