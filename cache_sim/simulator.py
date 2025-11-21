from typing import Type, List, Dict

from workload import WorkloadConfig, WorkloadGenerator
from cache_policies import CachePolicy


def run_single_experiment(
    policy_cls: Type[CachePolicy],
    cache_size: int,
    workload_cfg: WorkloadConfig,
) -> Dict:
    """
    Run one experiment for a given cache policy and workload configuration.
    Returns a dictionary with statistics and metadata.
    """
    generator = WorkloadGenerator(workload_cfg)
    object_costs = generator.generate_costs()
    requests = generator.generate_requests()

    policy = policy_cls(cache_size=cache_size, object_costs=object_costs)

    for obj in requests:
        policy.access(int(obj))

    stats = policy.get_stats()
    stats.update(
        {
            "policy": policy_cls.__name__,
            "cache_size": cache_size,
            "zipf_alpha": workload_cfg.zipf_alpha,
            "distribution": workload_cfg.distribution,
            "cost_distribution": workload_cfg.cost_distribution,
            "num_objects": workload_cfg.num_objects,
            "num_requests": workload_cfg.num_requests,
        }
    )
    return stats


def run_grid_experiments(
    policies: List[Type[CachePolicy]],
    cache_sizes: List[int],
    alphas: List[float],
    base_cfg: WorkloadConfig,
) -> List[Dict]:
    """
    Sweep over cache sizes and Zipf exponents for each policy.
    Returns a flat list of result dicts.
    """
    results: List[Dict] = []
    for alpha in alphas:
        for cache_size in cache_sizes:
            for policy_cls in policies:
                cfg = WorkloadConfig(
                    num_objects=base_cfg.num_objects,
                    num_requests=base_cfg.num_requests,
                    distribution=base_cfg.distribution,
                    zipf_alpha=alpha,
                    cost_distribution=base_cfg.cost_distribution,
                    min_cost=base_cfg.min_cost,
                    max_cost=base_cfg.max_cost,
                    slow_cost=base_cfg.slow_cost,
                    slow_fraction=base_cfg.slow_fraction,
                    seed=base_cfg.seed,
                )
                stats = run_single_experiment(policy_cls, cache_size, cfg)
                results.append(stats)
    return results
