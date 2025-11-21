from dataclasses import dataclass
from typing import Literal
import numpy as np

CostDist = Literal["uniform", "bimodal"]
DistType = Literal["zipf", "uniform"]


@dataclass
class WorkloadConfig:
    num_objects: int = 10_000
    num_requests: int = 100_000
    distribution: DistType = "zipf"
    zipf_alpha: float = 1.2  # must be > 1.0 for numpy's Zipf
    cost_distribution: CostDist = "bimodal"
    min_cost: int = 1        # for uniform / fast objects
    max_cost: int = 10       # for uniform
    slow_cost: int = 20      # for bimodal
    slow_fraction: float = 0.2
    seed: int = 42


class WorkloadGenerator:
    """
    Generates (requests, object_costs) according to the given config.
    - requests: sequence of object IDs in [0, num_objects)
    - object_costs: cost (e.g., ms) per object ID
    """
    def __init__(self, config: WorkloadConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def generate_costs(self) -> np.ndarray:
        cfg = self.config
        n = cfg.num_objects

        if cfg.cost_distribution == "uniform":
            costs = self.rng.integers(cfg.min_cost, cfg.max_cost + 1, size=n)
        elif cfg.cost_distribution == "bimodal":
            # Many cheap objects, some expensive ones
            costs = np.full(n, cfg.min_cost, dtype=int)
            num_slow = int(cfg.slow_fraction * n)
            slow_indices = self.rng.choice(n, size=num_slow, replace=False)
            costs[slow_indices] = cfg.slow_cost
        else:
            raise ValueError(f"Unknown cost_distribution: {cfg.cost_distribution}")
        return costs

    def generate_requests(self) -> np.ndarray:
        cfg = self.config
        n = cfg.num_objects
        m = cfg.num_requests

        if cfg.distribution == "uniform":
            return self.rng.integers(0, n, size=m)

        if cfg.distribution == "zipf":
            if cfg.zipf_alpha <= 1.0:
                raise ValueError(
                    f"zipf_alpha must be > 1.0 for numpy's Zipf; got {cfg.zipf_alpha}"
                )
            # Use Zipf and wrap into [0, n)
            raw = self.rng.zipf(cfg.zipf_alpha, size=m)
            # zipf returns values 1..inf, wrap to 0..n-1
            requests = (raw - 1) % n
            return requests.astype(int)

        raise ValueError(f"Unknown distribution: {cfg.distribution}")
