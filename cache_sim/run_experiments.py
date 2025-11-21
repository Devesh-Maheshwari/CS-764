"""
High-level script to run experiments and generate plots.

Usage:
    python run_experiments.py

This will:
  * simulate workloads for LFU and Weighted-LFU
  * print a summary table
  * save several matplotlib figures as PNGs under ./figures
"""

from typing import List, Dict
import os

import matplotlib.pyplot as plt

from workload import WorkloadConfig
from cache_policies import LFUCache, WeightedLFUCache
from simulator import run_grid_experiments


def summarize_results(results: List[Dict]) -> None:
    print("=== Summary (Average Access Time, lower is better) ===")
    print("policy\talpha\tcache_size\tavg_time\t hit_ratio")
    for r in sorted(
        results,
        key=lambda d: (d["policy"], d["zipf_alpha"], d["cache_size"]),
    ):
        print(
            f'{r["policy"]}\t{r["zipf_alpha"]:.2f}\t{r["cache_size"]}\t'
            f'{r["avg_access_time"]:.4f}\t{r["hit_ratio"]:.4f}'
        )


def plot_vs_cache_size(results: List[Dict], alpha: float, out_dir: str) -> None:
    subset = [r for r in results if abs(r["zipf_alpha"] - alpha) < 1e-9]
    cache_sizes = sorted({r["cache_size"] for r in subset})

    for metric in ["avg_access_time", "hit_ratio"]:
        plt.figure()
        for policy in sorted({r["policy"] for r in subset}):
            ys = []
            for cs in cache_sizes:
                vals = [r for r in subset if r["policy"] == policy and r["cache_size"] == cs]
                ys.append(vals[0][metric] if vals else float("nan"))

            plt.plot(cache_sizes, ys, marker="o", label=policy)

        plt.xlabel("Cache Size (objects)")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"{metric.replace('_', ' ').title()} vs Cache Size (alpha={alpha:.2f})")
        plt.legend()
        plt.grid(True)
        os.makedirs(out_dir, exist_ok=True)
        fname = os.path.join(out_dir, f"{metric}_vs_cache_alpha{alpha:.2f}.png")
        plt.tight_layout()
        plt.savefig(fname)
        plt.close()
        print(f"Saved {fname}")


def plot_vs_alpha(results: List[Dict], cache_size: int, out_dir: str) -> None:
    subset = [r for r in results if r["cache_size"] == cache_size]
    alphas = sorted({r["zipf_alpha"] for r in subset})

    for metric in ["avg_access_time", "hit_ratio"]:
        plt.figure()
        for policy in sorted({r["policy"] for r in subset}):
            ys = []
            for a in alphas:
                vals = [r for r in subset if r["policy"] == policy and abs(r["zipf_alpha"] - a) < 1e-9]
                ys.append(vals[0][metric] if vals else float("nan"))

            plt.plot(alphas, ys, marker="o", label=policy)

        plt.xlabel("Zipf alpha (skew)")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"{metric.replace('_', ' ').title()} vs Zipf Alpha (cache_size={cache_size})")
        plt.legend()
        plt.grid(True)
        os.makedirs(out_dir, exist_ok=True)
        fname = os.path.join(out_dir, f"{metric}_vs_alpha_cache{cache_size}.png")
        plt.tight_layout()
        plt.savefig(fname)
        plt.close()
        print(f"Saved {fname}")


def main():
    # Base workload configuration (you can tweak these for more experiments)
    base_cfg = WorkloadConfig(
        num_objects=10_000,
        num_requests=50_000,
        distribution="zipf",     # try "uniform" as a second workload type
        zipf_alpha=1.2,
        cost_distribution="bimodal",  # try "uniform" to simulate homogeneous storage
        min_cost=1,
        max_cost=5,
        slow_cost=20,
        slow_fraction=0.3,
        seed=42,
    )

    # Cache sizes and skew values to sweep over
    cache_sizes = [128, 256, 512]
    # NOTE: numpy.random.zipf requires alpha > 1.0
    alphas = [1.1, 1.2, 1.4, 1.6]

    policies = [LFUCache, WeightedLFUCache]

    results = run_grid_experiments(policies, cache_sizes, alphas, base_cfg)
    summarize_results(results)

    out_dir = "figures"
    # Representative plots for presentation
    plot_vs_cache_size(results, alpha=1.2, out_dir=out_dir)
    plot_vs_alpha(results, cache_size=256, out_dir=out_dir)


if __name__ == "__main__":
    main()
