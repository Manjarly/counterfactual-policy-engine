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
1. **Omitted Variable Bias (Confounding):** In historical logs, price surges occur when unobserved demand shocks (e.g., severe weather, concerts, binge releases) are high. Standard supervised ML erroneously learns a *positive* price elasticity slope ($dP/dY > 0$), resulting in hyper-aggressive, user-churning over-pricing.
2. **Out-of-Distribution (OOD) Policy Extrapolation:** Standard Q-learning catastrophically overestimates values for unexplored pricing actions in offline logs.
3. **Live Degradation Risk:** Deploying unvalidated exploration policies directly to live viewers/users causes severe revenue loss and churn.

**`Counterflow`** solves all three challenges by unifying **Robinson Double Machine Learning (DML)** for unconfounded elasticity, **Conservative Q-Learning (CQL)** for safe offline policy learning, and **Doubly Robust Off-Policy Evaluation (DR-OPE)** for pre-deployment guarantees.

---

## 🏛️ System Architecture & Workflow

```mermaid
flowchart TD
    subgraph S1 ["1. Spatio-Temporal Environment (H3 + Polars)"]
        H3["H3 Hexagonal Spatial Index"] --> Sim["City-Scale Supply/Demand Simulator"]
        Sim --> Log["Logged Trajectories: s, a, r, s', mu, W"]
    end

    subgraph S2 ["2. Causal Inference & Elasticity (EconML / DML)"]
        Log --> DML["Robinson Double Machine Learning"]
        DML --> CATE["Heterogeneous Elasticity Curve tau(X)"]
        DML --> Refute["Placebo & Refutation Tests"]
    end

    subgraph S3 ["3. Offline RL & Counterfactual Evaluation (PyTorch / OPE)"]
        Log --> CQL["Conservative Q-Learning / CQL"]
        CATE --> CQL
        CQL --> OPE["Off-Policy Evaluation: Doubly Robust & SNIS"]
    end

    subgraph S4 ["4. Distributed Real-Time Serving (FastAPI + Ray + Redis)"]
        FastAPI["FastAPI Async REST Service"] <--> Redis[("Redis Spatial State Cache")]
        FastAPI <--> RayWorkers["Ray Distributed Inference Pool"]
        RayWorkers --> DispatchOut["Sub-2ms Optimal Surge & Dispatch Decision"]
    end

    OPE --> Benchmark["5. Comparative Benchmark & Live UI"]
    DispatchOut --> Benchmark
```

---

## 🗺️ Visual Deep-Dive: Platform Components

### 1. Spatio-Temporal Hexagonal Grid (Uber H3 Topology)
Cities and regional edge networks are partitioned into multi-resolution H3 hexagons. Every hexagon tracks live active supply (vehicles / idle CDN edge capacity), pending demand, and localized demand shocks with spatial autocorrelation:

<div align="center">
  <img src="artifacts/spatial_h3_heatmap.png" alt="H3 Spatio-Temporal Hex Grid" width="700"/>
</div>

---

### 2. Causal Price Elasticity vs. Confounded ML Estimation
Why standard Supervised ML fails: When high demand shocks coincide with price surges, naive ML hallucinates that higher prices *cause* higher demand. **Double Machine Learning (DML)** orthogonalizes the nuisance components, recovering the true downward-sloping causal elasticity $\tau(X)$ to maximize real expected revenue without user churn:

<div align="center">
  <img src="artifacts/causal_elasticity_curve.png" alt="Causal Elasticity Curve" width="850"/>
</div>

---

### 3. Policy Bake-Off: Revenue & Efficiency Benchmark
In an end-to-end evaluation on identical simulated environments, Counterflow’s Causal-RL Policy delivers **+105.3% revenue uplift vs. Naive Heuristics** and **+27.6% revenue uplift over Confounded Supervised ML**:

<div align="center">
  <img src="artifacts/benchmark_results.png" alt="Benchmark Results" width="850"/>
</div>

---

### 4. Off-Policy Evaluation (OPE): 95% Confidence Guarantees
Before deploying any decision policy to live user traffic, **Doubly Robust (DR) Estimators** and **Self-Normalized Importance Sampling (SNIS)** compute rigorous counterfactual value bounds:

<div align="center">
  <img src="artifacts/ope_value_comparison.png" alt="Off-Policy Evaluation Value" width="750"/>
</div>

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

```mermaid
flowchart LR
    W["Confounders W: Weather, Time, Zone"] -->|Nuisance Model g| Y_hat["Predicted Demand Y-hat"]
    W -->|Nuisance Model m| T_hat["Predicted Surge T-hat"]
    Y["Observed Demand Y"] -->|Subtract| Y_res["Residual Demand Y-tilde"]
    Y_hat -->|Subtract| Y_res
    T["Observed Surge T"] -->|Subtract| T_res["Residual Surge T-tilde"]
    T_hat -->|Subtract| T_res
    Y_res & T_res --> FinalReg["Orthogonalized CATE Stage: Y-tilde = tau(X) * T-tilde"]
    FinalReg --> PureATE["Unconfounded Causal Elasticity tau"]
```

### 2. Conservative Q-Learning (CQL) Discrete Loss
To penalize overestimation on out-of-distribution pricing actions:
$$\min_Q \alpha \cdot \mathbb{E}_{s \sim \mathcal{D}} \left[ \log \sum_a \exp(Q(s, a)) - \mathbb{E}_{a \sim \hat{\pi}_\beta(a|s)} [Q(s, a)] \right] + \frac{1}{2} \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \left( Q(s, a) - y \right)^2 \right]$$

### 3. Doubly Robust Off-Policy Evaluation (DR-OPE)
$$\hat{V}_{\text{DR}}(\pi) = \frac{1}{N} \sum_{i=1}^N \left[ \sum_a \pi(a | s_i) \hat{q}(s_i, a) + \frac{\pi(a_i | s_i)}{\pi_0(a_i | s_i)} \left( r_i - \hat{q}(s_i, a_i) \right) \right]$$
*Guarantee: Unbiased if EITHER the propensity model $\pi_0$ OR the outcome reward model $\hat{q}$ is correctly specified.*

---

## 📊 Benchmark Results Summary

| Decision Policy | Total Revenue ($) | Fulfilled Requests | Fulfillment Rate | Elasticity Bias ($\Delta \tau$) | Revenue Uplift vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Fixed Pricing** | $97,380 | 6,492 / 17,611 | 36.9% | N/A | Baseline |
| **Confounded Supervised ML** | $155,279 | 6,442 / 17,538 | 36.7% | $+0.055$ (Severe OVB) | $+59.5\%$ |
| **Counterflow Causal-RL (Ours)** | **$198,185** | **5,130 / 17,425** | **29.4%** | **$-0.0002$ (Unbiased)** | **$+103.5\%$** |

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
python scripts/run_simulation.py --timesteps 100 --agents 100
```

### 3. Train Double Machine Learning & Run Diagnostics
```bash
python scripts/train_causal_dml.py --data data/marketplace_logs.parquet
```

### 4. Train Offline RL (CQL) & Evaluate with OPE
```bash
python scripts/train_offline_rl.py --epochs 20 --batch-size 64
```

### 5. Run Full 3-Way Policy Bake-Off
```bash
python scripts/run_benchmark.py --timesteps 100
```

### 6. Start Real-Time FastAPI Dispatch Server
```bash
python scripts/start_server.py --port 8000
```
Open [`ui/index.html`](ui/index.html) in your browser to launch the interactive dark-mode dashboard!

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
