"""
H3 Spatio-Temporal Grid Engine.

Provides multi-resolution hexagonal spatial indexing, neighborhood topologies,
spatial distance calculations, and hierarchical grid aggregation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

try:
    import h3
    _H3_V4 = hasattr(h3, "latlng_to_cell")
except ImportError:
    h3 = None
    _H3_V4 = False


@dataclass(frozen=True)
class HexLocation:
    """Represents a geographic point and its H3 index."""
    lat: float
    lng: float
    h3_index: str
    resolution: int


@dataclass
class HexZoneMetrics:
    """Real-time supply, demand, and economic metrics for an H3 hexagon."""
    h3_index: str
    active_supply: int = 0
    pending_demand: int = 0
    base_price: float = 10.0
    surge_multiplier: float = 1.0
    conversion_rate: float = 1.0
    avg_wait_time_sec: float = 180.0
    unobserved_demand_shock: float = 0.0
    historical_trips: int = 0
    neighbors: List[str] = field(default_factory=list)

    @property
    def supply_demand_ratio(self) -> float:
        if self.pending_demand == 0:
            return float(self.active_supply) if self.active_supply > 0 else 1.0
        return self.active_supply / self.pending_demand

    @property
    def dynamic_price(self) -> float:
        return round(self.base_price * self.surge_multiplier, 2)


class H3GridManager:
    """
    Manages hexagonal spatial indexing using Uber's H3 library.
    Provides robust compatibility across H3 versions with a full 2D geometric fallback.
    """

    def __init__(self, default_resolution: int = 7):
        self.default_resolution = default_resolution
        self._index_cache: Dict[Tuple[float, float, int], str] = {}
        self._coord_cache: Dict[str, Tuple[float, float]] = {}

    def geo_to_h3(self, lat: float, lng: float, resolution: Optional[int] = None) -> str:
        res = resolution if resolution is not None else self.default_resolution
        cache_key = (round(lat, 5), round(lng, 5), res)
        if cache_key in self._index_cache:
            return self._index_cache[cache_key]

        if h3 is not None:
            if _H3_V4:
                idx = h3.latlng_to_cell(lat, lng, res)
            else:
                idx = h3.geo_to_h3(lat, lng, res)
        else:
            # High-resolution synthetic hexagonal bucket
            scale = 100.0 * (1.5 ** (res - 6))
            row = int(round(lat * scale))
            col = int(round(lng * scale))
            idx = f"8{res:x}{row & 0xFFFFFF:06x}{col & 0xFFFFFF:06x}"[:15]
            self._coord_cache[idx] = (lat, lng)

        self._index_cache[cache_key] = idx
        return idx

    def h3_to_geo(self, h3_index: str) -> Tuple[float, float]:
        if h3 is not None:
            if _H3_V4:
                lat, lng = h3.cell_to_latlng(h3_index)
            else:
                lat, lng = h3.h3_to_geo(h3_index)
            return float(lat), float(lng)
        
        if h3_index in self._coord_cache:
            return self._coord_cache[h3_index]
        return 37.7749, -122.4194

    def get_k_ring(self, h3_index: str, k: int = 1) -> List[str]:
        if h3 is not None:
            if _H3_V4:
                cells = h3.grid_disk(h3_index, k)
            else:
                cells = h3.k_ring(h3_index, k)
            return list(cells)

        # Synthetic 2D hexagonal disk generation
        center_lat, center_lng = self.h3_to_geo(h3_index)
        d_lat = 0.015
        d_lng = 0.018
        cells = {h3_index}

        for r in range(-k, k + 1):
            for c in range(-k, k + 1):
                if abs(r + c) <= k and (r != 0 or c != 0):
                    lat = center_lat + r * d_lat + (c * d_lat * 0.5)
                    lng = center_lng + c * d_lng * 0.866
                    cell_id = self.geo_to_h3(lat, lng)
                    cells.add(cell_id)

        return sorted(list(cells))

    def get_neighbors(self, h3_index: str) -> List[str]:
        ring = self.get_k_ring(h3_index, k=1)
        return [cell for cell in ring if cell != h3_index]

    def grid_distance(self, hex_a: str, hex_b: str) -> int:
        if hex_a == hex_b:
            return 0
        if h3 is not None:
            try:
                if _H3_V4:
                    return int(h3.grid_distance(hex_a, hex_b))
                else:
                    return int(h3.h3_distance(hex_a, hex_b))
            except Exception:
                pass

        lat_a, lng_a = self.h3_to_geo(hex_a)
        lat_b, lng_b = self.h3_to_geo(hex_b)
        km_dist = self.haversine_distance_km(lat_a, lng_a, lat_b, lng_b)
        return max(1, int(round(km_dist / 1.22)))

    @staticmethod
    def haversine_distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        radius = 6371.0
        d_lat = math.radians(lat2 - lat1)
        d_lng = math.radians(lng2 - lng1)
        a = (
            math.sin(d_lat / 2.0) ** 2
            + math.cos(math.radians(lat1))
            * math.cos(math.radians(lat2))
            * math.sin(d_lng / 2.0) ** 2
        )
        c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
        return radius * c

    def generate_city_grid(
        self,
        center_lat: float = 37.7749,
        center_lng: float = -122.4194,
        k_radius: int = 4,
        resolution: Optional[int] = None,
    ) -> List[str]:
        res = resolution if resolution is not None else self.default_resolution
        center_hex = self.geo_to_h3(center_lat, center_lng, res)
        grid_hexes = self.get_k_ring(center_hex, k_radius)
        return sorted(list(grid_hexes))
