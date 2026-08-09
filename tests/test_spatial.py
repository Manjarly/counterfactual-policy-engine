"""
Unit tests for H3 Spatio-Temporal Grid Manager and Marketplace Simulator.
"""

import numpy as np
import pytest

from counterflow.spatial.grid import H3GridManager, HexZoneMetrics
from counterflow.spatial.simulator import MarketplaceSimulator, SimulationConfig


def test_h3_grid_generation():
    grid = H3GridManager(default_resolution=7)
    city_hexes = grid.generate_city_grid(k_radius=2)
    assert len(city_hexes) > 1
    
    # Test centroid coordinates
    lat, lng = grid.h3_to_geo(city_hexes[0])
    assert 30.0 < lat < 45.0
    assert -130.0 < lng < -110.0


def test_h3_neighbors_and_distance():
    grid = H3GridManager(default_resolution=7)
    center_hex = grid.geo_to_h3(37.7749, -122.4194)
    neighbors = grid.get_neighbors(center_hex)
    
    assert len(neighbors) > 0
    assert center_hex not in neighbors
    
    dist_self = grid.grid_distance(center_hex, center_hex)
    assert dist_self == 0
    
    if neighbors:
        dist_neighbor = grid.grid_distance(center_hex, neighbors[0])
        assert dist_neighbor >= 1


def test_marketplace_simulator_step():
    config = SimulationConfig(
        num_timesteps=10,
        num_supply_agents=20,
        base_demand_rate=3.0,
        seed=123,
    )
    sim = MarketplaceSimulator(config)
    state = sim.step()
    
    assert state.timestep == 0
    assert state.total_pending_demand > 0
    assert len(state.hex_metrics) > 0
    assert len(sim.logged_trajectories) > 0


def test_marketplace_simulation_run():
    config = SimulationConfig(
        num_timesteps=5,
        num_supply_agents=25,
        base_demand_rate=4.0,
        seed=42,
    )
    sim = MarketplaceSimulator(config)
    history = sim.run_simulation(num_steps=5)
    
    assert len(history) == 5
    assert len(sim.logged_trajectories) > 10
    
    # Verify logged trajectory schema
    first_row = sim.logged_trajectories[0]
    required_keys = [
        "timestep", "hex_id", "active_supply", "pending_demand",
        "supply_demand_ratio", "unobserved_shock", "user_price_sensitivity",
        "surge_action", "offered_price", "logging_propensity",
        "converted", "fulfilled", "reward",
    ]
    for key in required_keys:
        assert key in first_row
