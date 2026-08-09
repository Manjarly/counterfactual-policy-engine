"""
Spatio-Temporal Marketplace & CDN Traffic Simulator.

Simulates city-scale dynamic supply/demand interactions with spatio-temporal
autocorrelation, surge pricing responses, and realistic unobserved confounding.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from counterflow.spatial.grid import H3GridManager, HexZoneMetrics


@dataclass
class SimulationConfig:
    """Configuration parameters for spatio-temporal market simulation."""
    center_lat: float = 37.7749  # San Francisco coordinates
    center_lng: float = -122.4194
    grid_radius: int = 3  # ~37 hexes at res 7
    resolution: int = 7
    num_timesteps: int = 200
    num_supply_agents: int = 150
    base_demand_rate: float = 8.0  # requests per hex per step
    base_price: float = 15.0
    true_base_elasticity: float = -0.065  # Ground-truth causal price sensitivity
    confounding_strength: float = 0.85   # Degree of unobserved demand shock bias
    spatial_correlation: float = 0.45    # Spillover correlation between adjacent hexes
    seed: int = 42


@dataclass
class DemandRequest:
    """Represents a consumer/viewer demand request."""
    request_id: str
    timestep: int
    origin_hex: str
    destination_hex: str
    trip_distance_km: float
    base_fare: float
    offered_price: float
    surge_multiplier: float
    user_price_sensitivity: float  # Heterogeneous feature X
    unobserved_demand_shock: float  # Confounder W (unobserved in naive models)
    converted: bool = False
    fulfilled: bool = False
    revenue: float = 0.0
    wait_time_sec: float = 0.0


@dataclass
class SupplyAgent:
    """Represents a mobile supplier (driver / edge delivery unit)."""
    agent_id: str
    current_hex: str
    is_available: bool = True
    busy_until_timestep: int = 0
    total_trips: int = 0
    total_revenue: float = 0.0


@dataclass
class MarketState:
    """Full snapshot of the marketplace at timestep t."""
    timestep: int
    hex_metrics: Dict[str, HexZoneMetrics]
    total_active_supply: int
    total_pending_demand: int
    total_fulfilled: int
    total_revenue: float


class MarketplaceSimulator:
    """
    Simulates a multi-zone hexagonal marketplace with realistic causal data generation.
    Generates rich trajectories containing state, action, reward, propensity, and confounders.
    """

    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()
        self.grid = H3GridManager(default_resolution=self.config.resolution)
        self.hex_ids = self.grid.generate_city_grid(
            center_lat=self.config.center_lat,
            center_lng=self.config.center_lng,
            k_radius=self.config.grid_radius,
            resolution=self.config.resolution,
        )
        self.rng = np.random.default_rng(self.config.seed)
        random.seed(self.config.seed)

        self.hex_neighbors: Dict[str, List[str]] = {
            h: self.grid.get_neighbors(h) for h in self.hex_ids
        }
        center_hex = self.hex_ids[len(self.hex_ids) // 2]
        self.hex_attractiveness: Dict[str, float] = {}
        for h in self.hex_ids:
            dist = self.grid.grid_distance(center_hex, h)
            self.hex_attractiveness[h] = max(0.2, 1.0 - 0.15 * dist)

        self.supply_agents: List[SupplyAgent] = []
        self.hex_metrics: Dict[str, HexZoneMetrics] = {}
        self.logged_trajectories: List[Dict[str, Any]] = []
        self.current_timestep = 0

        self._initialize_market()

    def _initialize_market(self) -> None:
        self.hex_metrics = {
            h: HexZoneMetrics(
                h3_index=h,
                base_price=self.config.base_price,
                neighbors=self.hex_neighbors[h],
            )
            for h in self.hex_ids
        }

        probs = np.array([self.hex_attractiveness[h] for h in self.hex_ids])
        probs = probs / probs.sum()
        assigned_hexes = self.rng.choice(self.hex_ids, size=self.config.num_supply_agents, p=probs)

        self.supply_agents = [
            SupplyAgent(agent_id=f"agent_{i:04d}", current_hex=assigned_hexes[i])
            for i in range(self.config.num_supply_agents)
        ]
        self._update_spatial_supply_counts()

    def _update_spatial_supply_counts(self) -> None:
        for m in self.hex_metrics.values():
            m.active_supply = 0

        for agent in self.supply_agents:
            if agent.is_available and agent.current_hex in self.hex_metrics:
                self.hex_metrics[agent.current_hex].active_supply += 1

    def _generate_unobserved_shocks(self) -> Dict[str, float]:
        raw_shocks = {h: self.rng.normal(0.0, 1.0) for h in self.hex_ids}
        smoothed_shocks = {}
        for h, shock in raw_shocks.items():
            neighbor_shocks = [raw_shocks[n] for n in self.hex_neighbors[h] if n in raw_shocks]
            if neighbor_shocks:
                smoothed = (1.0 - self.config.spatial_correlation) * shock + self.config.spatial_correlation * np.mean(neighbor_shocks)
            else:
                smoothed = shock
            smoothed_shocks[h] = float(smoothed)

        return smoothed_shocks

    def step(
        self,
        pricing_policy_fn: Optional[Any] = None,
        dispatch_policy_fn: Optional[Any] = None,
    ) -> MarketState:
        t = self.current_timestep
        self.current_timestep += 1

        for agent in self.supply_agents:
            if not agent.is_available and agent.busy_until_timestep <= t:
                agent.is_available = True

        self._update_spatial_supply_counts()
        shocks = self._generate_unobserved_shocks()
        time_factor = 1.0 + 0.4 * math.sin(2.0 * math.pi * (t % 24) / 24.0)

        step_requests: List[DemandRequest] = []
        step_fulfilled = 0
        step_revenue = 0.0

        for h in self.hex_ids:
            metric = self.hex_metrics[h]
            shock = shocks[h]
            metric.unobserved_demand_shock = shock

            lambda_rate = max(
                0.5,
                self.config.base_demand_rate
                * self.hex_attractiveness[h]
                * time_factor
                * math.exp(0.35 * shock),
            )
            num_requests = int(self.rng.poisson(lambda_rate))
            metric.pending_demand = num_requests

            if pricing_policy_fn is not None:
                surge = float(pricing_policy_fn(metric, self))
                logging_propensity = 1.0
            else:
                tightness = max(0.5, min(3.0, (num_requests + 1.0) / (metric.active_supply + 1.0)))
                confounded_signal = 0.35 * tightness + self.config.confounding_strength * 0.25 * shock
                noise = self.rng.normal(0.0, 0.15)
                raw_surge = 1.0 + max(0.0, confounded_signal + noise)
                surge_buckets = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5]
                surge = float(min(surge_buckets, key=lambda b: abs(b - raw_surge)))
                
                logits = [-abs(b - (1.0 + confounded_signal)) / 0.2 for b in surge_buckets]
                exp_logits = np.exp(logits - np.max(logits))
                probs = exp_logits / exp_logits.sum()
                bucket_idx = surge_buckets.index(surge)
                logging_propensity = float(probs[bucket_idx])

            metric.surge_multiplier = surge
            offered_fare = metric.dynamic_price

            available_drivers_in_zone = [
                a for a in self.supply_agents if a.is_available and a.current_hex == h
            ]

            zone_converted = 0
            for req_idx in range(num_requests):
                dest_h = self.rng.choice(self.hex_ids)
                dist_km = max(1.0, float(self.grid.grid_distance(h, dest_h)) * 1.35)
                user_sensitivity = float(self.rng.uniform(0.6, 1.4))
                heterogeneous_elasticity = self.config.true_base_elasticity * user_sensitivity

                utility = (
                    1.8
                    + heterogeneous_elasticity * (surge - 1.0) * 15.0
                    + 0.55 * shock
                    - 0.08 * dist_km
                )
                p_convert = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, utility))))
                converted = bool(self.rng.random() < p_convert)

                req = DemandRequest(
                    request_id=f"req_t{t}_{h}_{req_idx:03d}",
                    timestep=t,
                    origin_hex=h,
                    destination_hex=dest_h,
                    trip_distance_km=dist_km,
                    base_fare=self.config.base_price,
                    offered_price=offered_fare,
                    surge_multiplier=surge,
                    user_price_sensitivity=user_sensitivity,
                    unobserved_demand_shock=shock,
                    converted=converted,
                )

                if converted:
                    zone_converted += 1
                    if available_drivers_in_zone:
                        matched_agent = available_drivers_in_zone.pop(0)
                        matched_agent.is_available = False
                        trip_duration = max(1, int(round(dist_km / 3.0)))
                        matched_agent.busy_until_timestep = t + trip_duration
                        matched_agent.current_hex = dest_h
                        matched_agent.total_trips += 1
                        matched_agent.total_revenue += offered_fare

                        req.fulfilled = True
                        req.revenue = offered_fare
                        req.wait_time_sec = float(self.rng.uniform(90, 240))
                        step_fulfilled += 1
                        step_revenue += offered_fare
                    else:
                        req.fulfilled = False
                        req.wait_time_sec = 600.0

                step_requests.append(req)

                self.logged_trajectories.append({
                    "timestep": t,
                    "hex_id": h,
                    "active_supply": metric.active_supply,
                    "pending_demand": metric.pending_demand,
                    "supply_demand_ratio": metric.supply_demand_ratio,
                    "unobserved_shock": shock,
                    "user_price_sensitivity": user_sensitivity,
                    "surge_action": surge,
                    "offered_price": offered_fare,
                    "logging_propensity": logging_propensity,
                    "converted": 1 if req.converted else 0,
                    "fulfilled": 1 if req.fulfilled else 0,
                    "reward": req.revenue if req.fulfilled else 0.0,
                    "next_supply": metric.active_supply,
                })

            conversion_rate = (zone_converted / num_requests) if num_requests > 0 else 1.0
            metric.conversion_rate = round(conversion_rate, 3)

        self._update_spatial_supply_counts()
        total_supply = sum(1 for a in self.supply_agents if a.is_available)
        total_demand = sum(m.pending_demand for m in self.hex_metrics.values())

        return MarketState(
            timestep=t,
            hex_metrics=dict(self.hex_metrics),
            total_active_supply=total_supply,
            total_pending_demand=total_demand,
            total_fulfilled=step_fulfilled,
            total_revenue=round(step_revenue, 2),
        )

    def run_simulation(
        self,
        num_steps: Optional[int] = None,
        pricing_policy_fn: Optional[Any] = None,
    ) -> List[MarketState]:
        steps = num_steps or self.config.num_timesteps
        history = []
        for _ in range(steps):
            state = self.step(pricing_policy_fn=pricing_policy_fn)
            history.append(state)
        return history
