"""
Distributed Ray Inference Actor Pool.

Orchestrates distributed parallel evaluation of offline policies and causal elasticity curves
across a cluster of Ray workers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import ray
except ImportError:
    ray = None


class LocalInferenceWorker:
    """Worker performing local batched policy scoring and elasticity estimation."""

    def __init__(self, worker_id: int = 0):
        self.worker_id = worker_id

    def score_batch(
        self,
        states: np.ndarray,
        q_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if q_weights is None:
            ratio = states[:, 2]
            surge_indices = np.where(ratio < 0.8, 4, np.where(ratio > 1.5, 0, 2))
            return surge_indices
        return np.argmax(np.dot(states, q_weights), axis=1)

    def evaluate_elasticity_batch(
        self,
        user_sensitivities: np.ndarray,
        base_elasticity: float = -0.065,
    ) -> np.ndarray:
        return base_elasticity * user_sensitivities


if ray is not None:
    @ray.remote
    class RayInferenceWorker(LocalInferenceWorker):
        """Ray remote actor wrapper for distributed execution."""
        pass
else:
    RayInferenceWorker = None


class DistributedInferencePool:
    """
    Manages a pool of distributed Ray workers with automatic local worker fallback.
    """

    def __init__(self, num_workers: int = 4, use_ray: bool = False):
        self.num_workers = num_workers
        self.use_ray = use_ray and (ray is not None)
        self.workers: List[Any] = []

        self._initialize_pool()

    def _initialize_pool(self) -> None:
        if self.use_ray:
            try:
                if not ray.is_initialized():
                    ray.init(ignore_reinit_error=True, num_cpus=self.num_workers)
                self.workers = [RayInferenceWorker.remote(worker_id=i) for i in range(self.num_workers)]
                return
            except Exception:
                self.use_ray = False

        self.workers = [LocalInferenceWorker(worker_id=i) for i in range(self.num_workers)]

    def parallel_score_states(self, states: np.ndarray) -> np.ndarray:
        n = len(states)
        if n == 0:
            return np.array([], dtype=np.int64)

        splits = np.array_split(states, self.num_workers)

        if self.use_ray:
            futures = [
                self.workers[i].score_batch.remote(splits[i])
                for i in range(self.num_workers)
                if len(splits[i]) > 0
            ]
            results = ray.get(futures)
            return np.concatenate(results)
        else:
            results = [
                self.workers[i].score_batch(splits[i])
                for i in range(self.num_workers)
                if len(splits[i]) > 0
            ]
            return np.concatenate(results)

    def shutdown(self) -> None:
        if self.use_ray and ray is not None and ray.is_initialized():
            try:
                ray.shutdown()
            except Exception:
                pass
        self.workers.clear()
