"""
Unit tests for Polars pipeline, Redis cache, and FastAPI endpoints.
"""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from counterflow.spatial.grid import HexZoneMetrics
from counterflow.streaming.cache import RedisStateStore
from counterflow.streaming.polars_pipeline import PolarsStreamingPipeline
from counterflow.streaming.server import create_app


def test_polars_streaming_pipeline():
    sample_events = [
        {
            "timestep": 1,
            "hex_id": "hex_01",
            "active_supply": 10,
            "pending_demand": 8,
            "supply_demand_ratio": 1.25,
            "unobserved_shock": 0.1,
            "user_price_sensitivity": 1.0,
            "surge_action": 1.2,
            "converted": 1,
            "reward": 18.0,
            "logging_propensity": 0.4,
        },
        {
            "timestep": 1,
            "hex_id": "hex_01",
            "active_supply": 10,
            "pending_demand": 8,
            "supply_demand_ratio": 1.25,
            "unobserved_shock": 0.1,
            "user_price_sensitivity": 1.2,
            "surge_action": 1.4,
            "converted": 0,
            "reward": 0.0,
            "logging_propensity": 0.3,
        },
    ]
    
    df = PolarsStreamingPipeline.process_event_batch(sample_events)
    assert df.height == 2
    
    features = PolarsStreamingPipeline.prepare_training_features(df)
    assert len(features["y"]) == 2
    assert len(features["t"]) == 2
    assert features["w"].shape == (2, 4)


def test_redis_state_store_fallback():
    cache = RedisStateStore()
    hex_id = "hex_test_123"
    metric = HexZoneMetrics(
        h3_index=hex_id,
        active_supply=12,
        pending_demand=15,
        base_price=18.0,
        surge_multiplier=1.4,
    )
    
    cache.set_hex_metrics(hex_id, metric)
    retrieved = cache.get_hex_metrics(hex_id)
    
    assert retrieved is not None
    assert retrieved.h3_index == hex_id
    assert retrieved.active_supply == 12
    assert retrieved.surge_multiplier == 1.4


def test_fastapi_endpoints():
    app = create_app()
    client = TestClient(app)
    
    # Health endpoint
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    
    # Dispatch endpoint
    payload = {
        "origin_lat": 37.7749,
        "origin_lng": -122.4194,
        "user_price_sensitivity": 1.1,
        "base_fare": 15.0,
    }
    res = client.post("/dispatch", json=payload)
    assert res.status_code == 200
    d_data = res.json()
    assert "recommended_surge" in d_data
    assert d_data["recommended_surge"] >= 1.0
    assert "predicted_conversion_probability" in d_data
    assert "expected_revenue" in d_data
    
    # Elasticity endpoint
    res = client.post("/estimate-elasticity", json={"user_price_sensitivity": 1.0, "base_fare": 15.0})
    assert res.status_code == 200
    e_data = res.json()
    assert "optimal_surge" in e_data
    assert len(e_data["surges"]) > 0
