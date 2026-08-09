"""
FastAPI Real-Time Spatio-Temporal Dynamic Pricing & Causal Dispatch Service.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import numpy as np

from counterflow.causal.dml import DoubleMLEstimator
from counterflow.causal.elasticity import CausalElasticityModel
from counterflow.policy.cql import ConservativeQLearner
from counterflow.spatial.grid import H3GridManager, HexZoneMetrics
from counterflow.streaming.cache import RedisStateStore
from counterflow.streaming.ray_actors import DistributedInferencePool


class DispatchRequest(BaseModel):
    origin_lat: float = Field(default=37.7749, description="Rider/viewer origin latitude")
    origin_lng: float = Field(default=-122.4194, description="Rider/viewer origin longitude")
    user_price_sensitivity: float = Field(default=1.0, ge=0.2, le=3.0, description="Heterogeneous feature X")
    base_fare: float = Field(default=15.0, gt=0, description="Base trip/content fare in USD")


class DispatchResponse(BaseModel):
    origin_hex: str
    recommended_surge: float
    offered_price: float
    predicted_conversion_probability: float
    expected_revenue: float
    supply_demand_ratio: float
    active_supply_count: int
    algorithm_used: str


class ElasticityRequest(BaseModel):
    user_price_sensitivity: float = 1.0
    base_fare: float = 15.0


class ElasticityResponse(BaseModel):
    optimal_surge: float
    max_expected_revenue: float
    point_elasticity_at_optimal: float
    ate_elasticity_slope: float
    surges: List[float]
    expected_revenues: List[float]


def create_app() -> FastAPI:
    app = FastAPI(
        title="Counterflow Dynamic Pricing & Causal Dispatch API",
        description="Distributed Causal Decision Platform for Spatio-Temporal Pricing & Policy Dispatch",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    grid = H3GridManager(default_resolution=7)
    cache = RedisStateStore()
    pool = DistributedInferencePool(num_workers=2, use_ray=False)
    causal_model = CausalElasticityModel()
    cql_agent = ConservativeQLearner()

    city_hexes = grid.generate_city_grid(k_radius=2)
    for h in city_hexes:
        cache.set_hex_metrics(
            h,
            HexZoneMetrics(
                h3_index=h,
                active_supply=8,
                pending_demand=6,
                base_price=15.0,
                surge_multiplier=1.2,
            ),
        )

    @app.get("/health")
    def health_check() -> Dict[str, Any]:
        return {
            "status": "healthy",
            "service": "counterflow-dispatch-engine",
            "redis_connected": cache.is_connected(),
            "ray_workers": pool.num_workers,
            "version": "0.1.0",
        }

    @app.post("/dispatch", response_model=DispatchResponse)
    def dispatch_decision(req: DispatchRequest) -> DispatchResponse:
        hex_id = grid.geo_to_h3(req.origin_lat, req.origin_lng)
        metrics = cache.get_hex_metrics(hex_id)
        if metrics is None:
            metrics = HexZoneMetrics(h3_index=hex_id, active_supply=5, pending_demand=5, base_price=req.base_fare)
            cache.set_hex_metrics(hex_id, metrics)

        ratio = metrics.supply_demand_ratio

        surge = causal_model.recommend_optimal_surge(
            user_feature_x=None,
            supply_demand_ratio=ratio,
        )
        offered_price = round(req.base_fare * surge, 2)

        p_conv = round(max(0.1, min(0.98, 0.85 - 0.18 * (surge - 1.0) * req.user_price_sensitivity)), 3)
        expected_rev = round(offered_price * p_conv, 2)

        metrics.surge_multiplier = surge
        metrics.pending_demand += 1
        cache.set_hex_metrics(hex_id, metrics)

        return DispatchResponse(
            origin_hex=hex_id,
            recommended_surge=surge,
            offered_price=offered_price,
            predicted_conversion_probability=p_conv,
            expected_revenue=expected_rev,
            supply_demand_ratio=round(ratio, 2),
            active_supply_count=metrics.active_supply,
            algorithm_used="Counterflow Causal-RL Multiplier",
        )

    @app.post("/estimate-elasticity", response_model=ElasticityResponse)
    def estimate_elasticity(req: ElasticityRequest) -> ElasticityResponse:
        surges = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5]
        ate_slope = -0.065 * req.user_price_sensitivity
        revenues = []
        for s in surges:
            p_c = max(0.05, min(0.98, 0.80 + ate_slope * (s - 1.0) * 8.0))
            revenues.append(round(s * req.base_fare * p_c, 2))

        best_idx = int(np.argmax(revenues))

        return ElasticityResponse(
            optimal_surge=surges[best_idx],
            max_expected_revenue=revenues[best_idx],
            point_elasticity_at_optimal=round(ate_slope * surges[best_idx], 4),
            ate_elasticity_slope=round(ate_slope, 4),
            surges=surges,
            expected_revenues=revenues,
        )

    @app.get("/hex-metrics")
    def get_all_hex_metrics() -> List[Dict[str, Any]]:
        metrics_list = []
        for h in city_hexes:
            m = cache.get_hex_metrics(h)
            if m:
                lat, lng = grid.h3_to_geo(h)
                metrics_list.append({
                    "hex_id": h,
                    "lat": lat,
                    "lng": lng,
                    "active_supply": m.active_supply,
                    "pending_demand": m.pending_demand,
                    "supply_demand_ratio": round(m.supply_demand_ratio, 2),
                    "surge_multiplier": m.surge_multiplier,
                    "conversion_rate": m.conversion_rate,
                })
        return metrics_list

    return app


app = create_app()
