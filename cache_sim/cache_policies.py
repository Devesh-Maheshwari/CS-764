from abc import ABC, abstractmethod
from typing import Dict, Set
import numpy as np


class CachePolicy(ABC):
    """
    Base class for cache replacement policies.

    We assume:
      - object_costs[obj_id] gives cost to fetch on a miss
      - cache hit cost is a constant cache_hit_cost
    """
    def __init__(self, cache_size: int, object_costs: np.ndarray, cache_hit_cost: int = 1):
        self.cache_size = cache_size
        self.object_costs = object_costs
        self.cache_hit_cost = cache_hit_cost
        self.reset()

    def reset(self):
        self.cache: Set[int] = set()
        self.freq: Dict[int, int] = {}
        self.num_requests: int = 0
        self.num_hits: int = 0
        self.total_time: float = 0.0

    def access(self, obj_id: int) -> float:
        """
        Process a single access and return the access time
        (cache hit cost or backend cost).
        """
        self.num_requests += 1

        if obj_id in self.cache:
            self.num_hits += 1
            access_time = float(self.cache_hit_cost)
            self._record_hit(obj_id)
        else:
            backend_cost = float(self.object_costs[obj_id])
            access_time = backend_cost
            self._handle_miss(obj_id)

        self.total_time += access_time
        return access_time

    @abstractmethod
    def _record_hit(self, obj_id: int) -> None:
        ...

    @abstractmethod
    def _handle_miss(self, obj_id: int) -> None:
        ...

    def get_stats(self):
        if self.num_requests == 0:
            hit_ratio = 0.0
            avg_time = 0.0
        else:
            hit_ratio = self.num_hits / self.num_requests
            avg_time = self.total_time / self.num_requests
        return {
            "requests": self.num_requests,
            "hits": self.num_hits,
            "hit_ratio": hit_ratio,
            "avg_access_time": avg_time,
        }


class LFUCache(CachePolicy):
    """
    Standard Least Frequently Used (LFU) cache.
    Evicts the object with the lowest access frequency.
    """
    def _record_hit(self, obj_id: int) -> None:
        self.freq[obj_id] = self.freq.get(obj_id, 0) + 1

    def _handle_miss(self, obj_id: int) -> None:
        # Update frequency for this object
        self.freq[obj_id] = self.freq.get(obj_id, 0) + 1

        # Free slot available
        if len(self.cache) < self.cache_size:
            self.cache.add(obj_id)
            return

        # Cache full: choose victim with smallest frequency (tie-break by id)
        victim = min(self.cache, key=lambda oid: (self.freq.get(oid, 0), oid))
        if victim in self.cache:
            self.cache.remove(victim)
        self.cache.add(obj_id)


class WeightedLFUCache(CachePolicy):
    """
    Weighted-LFU (W-LFU) cache.

    Each object has:
      - frequency f
      - cost (weight) c = object_costs[obj_id]

    Eviction criterion: evict smallest score = f * c
    (and tie-break by ID). High-cost, frequently used
    objects are more likely to stay in the cache.
    """
    def _record_hit(self, obj_id: int) -> None:
        self.freq[obj_id] = self.freq.get(obj_id, 0) + 1

    def _handle_miss(self, obj_id: int) -> None:
        self.freq[obj_id] = self.freq.get(obj_id, 0) + 1

        # Free slot available
        if len(self.cache) < self.cache_size:
            self.cache.add(obj_id)
            return

        def score(oid: int) -> float:
            f = self.freq.get(oid, 0)
            c = float(self.object_costs[oid])
            return f * c

        victim = min(self.cache, key=lambda oid: (score(oid), oid))
        if victim in self.cache:
            self.cache.remove(victim)
        self.cache.add(obj_id)
