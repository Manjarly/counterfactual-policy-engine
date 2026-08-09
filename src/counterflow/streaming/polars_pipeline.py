"""
Polars High-Performance Streaming & Feature Engineering Pipeline.

Performs vectorized window aggregations, rolling supply/demand metrics,
and fast data-frame transformations for offline/online training logs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import polars as pl


class PolarsStreamingPipeline:
    """
    Ultra-fast tabular processing pipeline powered by Polars.
    """

    @staticmethod
    def process_event_batch(events: List[Dict[str, Any]]) -> pl.DataFrame:
        if not events:
            return pl.DataFrame()
        return pl.from_dicts(events)

    @staticmethod
    def compute_hex_aggregates(df: pl.DataFrame, window_size_timesteps: int = 5) -> pl.DataFrame:
        if df.is_empty():
            return pl.DataFrame()

        agg_df = (
            df.lazy()
            .group_by("hex_id")
            .agg([
                pl.col("converted").mean().alias("recent_conversion_rate"),
                pl.col("reward").sum().alias("recent_total_revenue"),
                pl.col("pending_demand").mean().alias("avg_pending_demand"),
                pl.col("active_supply").mean().alias("avg_active_supply"),
                pl.col("surge_action").mean().alias("avg_surge_multiplier"),
                pl.len().alias("total_request_count"),
            ])
            .collect()
        )
        return agg_df

    @staticmethod
    def prepare_training_features(df: pl.DataFrame) -> Dict[str, np.ndarray]:
        if df.is_empty():
            raise ValueError("Empty DataFrame provided for feature extraction.")

        y = df.select("converted").to_numpy().ravel().astype(np.float64)
        t = df.select("surge_action").to_numpy().ravel().astype(np.float64)

        w_cols = ["unobserved_shock", "supply_demand_ratio", "pending_demand", "active_supply"]
        w = df.select(w_cols).to_numpy().astype(np.float64)

        x = df.select("user_price_sensitivity").to_numpy().astype(np.float64)

        rewards = df.select("reward").to_numpy().ravel().astype(np.float32)
        propensities = df.select("logging_propensity").to_numpy().ravel().astype(np.float32)

        return {
            "y": y,
            "t": t,
            "w": w,
            "x": x,
            "rewards": rewards,
            "propensities": propensities,
        }
