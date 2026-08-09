"""
Redis State Cache for Real-Time Spatio-Temporal Metrics.

Provides sub-millisecond lookups for H3 hexagonal supply/demand ratios and dynamic prices.
Features automatic fallback to an in-memory store if Redis is unavailable.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional

try:
    import redis
except ImportError:
    redis = None

from counterflow.spatial.grid import HexZoneMetrics


class RedisStateStore:
    """
    Manages real-time spatial state in Redis with automatic in-memory fallback.
    """

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self.host = host
        self.port = port
        self.db = db
        self.client: Optional[Any] = None
        self._in_memory_store: Dict[str, str] = {}
        self._connect()

    def _connect(self) -> None:
        if redis is not None:
            try:
                client = redis.Redis(
                    host=self.host,
                    port=self.port,
                    db=self.db,
                    socket_connect_timeout=0.5,
                    decode_responses=True,
                )
                client.ping()
                self.client = client
            except Exception:
                self.client = None
        else:
            self.client = None

    def is_connected(self) -> bool:
        if self.client is None:
            return False
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    def set_hex_metrics(self, hex_id: str, metrics: HexZoneMetrics, ttl_sec: int = 300) -> None:
        data_str = json.dumps({
            "h3_index": metrics.h3_index,
            "active_supply": metrics.active_supply,
            "pending_demand": metrics.pending_demand,
            "base_price": metrics.base_price,
            "surge_multiplier": metrics.surge_multiplier,
            "conversion_rate": metrics.conversion_rate,
            "avg_wait_time_sec": metrics.avg_wait_time_sec,
            "unobserved_demand_shock": metrics.unobserved_demand_shock,
            "neighbors": metrics.neighbors,
        })
        key = f"hex:{hex_id}"

        if self.client is not None:
            try:
                self.client.set(key, data_str, ex=ttl_sec)
                return
            except Exception:
                pass
        self._in_memory_store[key] = data_str

    def get_hex_metrics(self, hex_id: str) -> Optional[HexZoneMetrics]:
        key = f"hex:{hex_id}"
        data_str = None

        if self.client is not None:
            try:
                data_str = self.client.get(key)
            except Exception:
                pass

        if data_str is None:
            data_str = self._in_memory_store.get(key)

        if not data_str:
            return None

        try:
            d = json.loads(data_str)
            return HexZoneMetrics(
                h3_index=d["h3_index"],
                active_supply=d.get("active_supply", 0),
                pending_demand=d.get("pending_demand", 0),
                base_price=d.get("base_price", 15.0),
                surge_multiplier=d.get("surge_multiplier", 1.0),
                conversion_rate=d.get("conversion_rate", 1.0),
                avg_wait_time_sec=d.get("avg_wait_time_sec", 180.0),
                unobserved_demand_shock=d.get("unobserved_demand_shock", 0.0),
                neighbors=d.get("neighbors", []),
            )
        except Exception:
            return None

    def get_all_hex_metrics(self, hex_ids: List[str]) -> Dict[str, HexZoneMetrics]:
        results = {}
        for h in hex_ids:
            m = self.get_hex_metrics(h)
            if m is not None:
                results[h] = m
        return results

    def clear(self) -> None:
        if self.client is not None:
            try:
                self.client.flushdb()
            except Exception:
                pass
        self._in_memory_store.clear()
