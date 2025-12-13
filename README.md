# Cost-Aware Caching Simulator

This repository implements a Python-based simulator for evaluating cache
replacement policies under heterogeneous storage costs. The project compares
**Least Frequently Used (LFU)** with a cost-aware variant, **Weighted-LFU
(W-LFU)**, which incorporates the backend retrieval cost into its eviction
decisions.

---

## 🚀 Features

- **Workload Generator (`workload.py`)**
  - Zipf-distributed request patterns  
  - Uniform backend object costs  

- **Cache Policies (`cache_policies.py`)**
  - LFU: maximises hit ratio  
  - Weighted-LFU: minimises average access time by preferring costly objects  

- **Simulator (`simulator.py`)**
  - Executes workloads, tracks hits/misses, and computes average access time  

- **Experiment Runner (`run_experiments.py`)**
  - Runs full sweeps over cache sizes and Zipf α values  
  - Produces summary metrics and plots  

---

## 📈 Key Result

- **LFU achieves higher hit ratios**, but  
- **Weighted-LFU consistently delivers lower average access time**, making it
more suitable for environments with heterogeneous storage or network costs.

---

## ▶️ Run the Experiments

```bash
python run_experiments.py
