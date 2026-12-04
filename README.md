# Beyond Strategy Switching: Learning Acquisition Functions with PPO for Cost-Aware Hydrogen-Storage MOF Discovery

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/Research-Academic%20Project-lightgrey.svg)](#citation--authors)

Reinforcement learning and Bayesian optimization framework for **cost-aware, dual-target discovery of hydrogen-storage Metal–Organic Frameworks (MOFs)** under strict CPU simulation-time budgets.

> **Paper:** *Beyond Strategy Switching: Learning Acquisition Functions with PPO for Cost-Aware Hydrogen-Storage MOF Discovery* (see [`IEEE_Paper_LaTeX/main.tex`](IEEE_Paper_LaTeX/main.tex) and [`IEEE_Paper_H2_MOF_RL.pdf`](IEEE_Paper_H2_MOF_RL.pdf))

---

## Overview

Screening Metal–Organic Frameworks (MOFs) for cryogenic hydrogen storage (100 bar, 77 K) via Grand Canonical Monte Carlo (GCMC) simulations requires balancing two competing targets:
- **Gravimetric Uptake ($\text{UG}$, wt.%):** favors light, high-porosity frameworks (top 10% threshold: $\ge 11.30\text{ wt.}\%$).
- **Volumetric Uptake ($\text{UV}$, g/L):** favors denser frameworks (top 10% threshold: $\ge 48.77\text{ g/L}$).

Across **65,271 MOFs** with recorded GCMC runtimes (`1.23 s` to `22,177 s`, median `6.9 s`, `212.8 CPU-hours` total), only **196 MOFs (0.30%)** lie in the top 10% of **both** targets ("elite MOFs").

This repository provides a **leakage-free benchmark** (disjoint 50% train / 25% validation / 25% test MOF worlds, hidden-label `Oracle`) and evaluates two RL paradigms against classical Bayesian Optimization (BO) baselines:

1. **Strategy-Switching RL (`CA-Rainbow-D3QN`):** A Rainbow-style Dueling Double DQN (with PER, NoisyNets, 3-step returns, and optional Counterfactual Experience Replay) that selects among 6 fixed acquisition strategies each round.
   - **Key Negative Result:** Even a label-aware per-round **oracle strategy switcher** stays below `Joint-PI` on validation (`33.0%` vs `36.5%` at 20 CPU-min; `66.5%` vs `72.3%` at 40 CPU-min), showing the 6-strategy discrete action space itself caps performance.
2. **Proposed `RL-Acq` (PPO-Trained Learned Acquisition Function):** Scores candidate MOFs directly by adding a learned neural residual to log Joint Probability of Improvement:

   $$s(x) = \log P_{\text{elite}}(x) + f_\theta(\phi(x))$$

   - The 10-feature MLP (`10 → 64 → 64 → 1`, `tanh`) is **zero-initialized** at the output layer so the untrained policy equals `Joint-PI` exactly (computed in `float64` to preserve ranking ties).
   - Trained with **Proximal Policy Optimization (PPO)** using a **group-relative baseline** across 4 rollouts on the same pool (no critic network required) and **Plackett–Luce** ordered batch sampling ($k=5$) via the **Gumbel-top-$k$ trick**.

<p align="center">
  <img src="H2_RL_Project/report_figs/arch_system.png" alt="System Architecture" width="85%" />
</p>

<p align="center">
  <img src="H2_RL_Project/report_figs/arch_policy.png" alt="RL-Acq Policy Network" width="60%" />
</p>

---

## Key Results (Held-Out Test World, 20 Seeds)

Each episode draws a pool of 10,000 test-world MOFs, initializes with 20 random simulations, fits ExtraTrees surrogates (40 trees each for UG and UV; 20 trees for log-runtime refitted every 3 rounds), and selects batches of $k=5$ MOFs until reaching a **20 CPU-min (1,200 s)** or **40 CPU-min (2,400 s)** GCMC runtime budget.

| Method | Recall @ 20 min (%) | Recall @ 40 min (%) | Precision @ 20 min (%) | Elite / CPU-h (20 min) |
| :--- | :---: | :---: | :---: | :---: |
| **RL-Acq PPO (proposed)** | **45.49 ± 13.93** | **77.51 ± 12.12** | 8.93 | **38.26** |
| UCB, UG-weighted | 41.35 ± 9.82 | 72.62 ± 10.15 | 8.65 | 34.95 |
| Joint-PI (BO baseline) | 40.66 ± 11.50 | 72.44 ± 12.80 | **8.98** | 34.68 |
| Joint-PI/cost (cost-aware BO) | 36.82 ± 14.48 | 67.24 ± 24.80 | 8.11 | 29.19 |
| CA-Rainbow-D3QN (v4 switcher) | 35.54 ± 16.53 | 65.68 ± 11.73 | 7.52 | 29.87 |
| Random strategy switch | 33.16 ± 9.89 | 58.99 ± 14.84 | 7.13 | 26.85 |
| Joint-UCB | 29.15 ± 9.39 | 63.89 ± 11.35 | 6.28 | 24.19 |
| UCB, UV-weighted | 21.01 ± 12.32 | 49.93 ± 11.77 | 4.69 | 17.44 |
| Uncertainty sampling | 2.44 ± 3.47 | 3.81 ± 3.74 | 0.50 | 2.09 |
| Random | 2.14 ± 2.77 | 3.56 ± 3.63 | 0.52 | 1.73 |

- **Statistical significance (paired two-sided Wilcoxon, Holm-corrected):** `RL-Acq` significantly outperforms **5 of 9** competitors at 20 min and **6 of 9** competitors at 40 min ($p_{\text{holm}} < 0.05$, including `CA-Rainbow-D3QN` at $p_{\text{holm}} = 0.0151$, Cohen's $d_z = 0.8445$), and wins more seeds than it loses against `Joint-PI` (11–12 wins) and `UCB, UG-weighted` (13–15 wins).
- **Cost awareness:** At 20 CPU-min, `RL-Acq` evaluates more MOFs than `Joint-PI` (`144.6` vs `128.55` simulations) at matching precision (`8.93%` vs `8.98%`).

<p align="center">
  <img src="H2_RL_Project/report_figs/fig1_discovery_curves.png" alt="Discovery Curves" width="90%" />
</p>

<p align="center">
  <img src="H2_RL_Project/report_figs/fig3_recall_bars.png" alt="Recall Comparison" width="90%" />
</p>

---

## Repository Structure

```text
.
├── H2_RL_Project/
│   ├── casa/
│   │   ├── acq_rl.py                 # Proposed RL-Acq (AcqPolicy, AcqAgent, Plackett-Luce PPO)
│   │   ├── env2.py                   # Dual-target cost-aware environment (DualEnv, Oracle, ExtraTrees)
│   │   ├── agent2.py                 # Strategy-switching Rainbow / CF-D3QN / Vanilla DQN agents
│   │   ├── env.py                    # Earlier single-target (UG top-1%) environment
│   │   └── agent.py                  # Earlier D3QN-PER agent
│   ├── data/
│   │   ├── h2_structure_descriptors.csv  # 65,271 MOFs: structural descriptors, UG/UV uptakes, GCMC runtimes
│   │   └── h2_cell_params.csv            # MOF crystallographic cell parameters
│   ├── H2_MOF_RL_Kaggle_v5.ipynb     # End-to-end Kaggle notebook for RL-Acq (PPO) + CA-Rainbow-D3QN + baselines
│   ├── H2_MOF_RL_Kaggle_v4.ipynb     # Strategy-switching RL benchmark notebook (v4)
│   ├── H2_MOF_RL_Kaggle_v3.ipynb     # Earlier v3 experiment notebook
│   ├── CASA_D3QN_PER_Kaggle*.ipynb   # Single-target CASA-D3QN-PER notebooks
│   ├── train2.py / evaluate2.py / analyze2.py  # Modular dual-target training, evaluation, and plotting functions
│   ├── train.py / evaluate.py / analyze.py     # CLI scripts for single-target (v1) experiments
│   ├── _validate_local.py            # Quick local sanity-check script for strategy-switching RL
│   ├── kaggle_run_v5/                # Final v5 checkpoints, logs, eval_runs.csv, tables, and figures
│   ├── kaggle_run_v4/                # v4 checkpoints, logs, tables, and figures
│   ├── kaggle_run1/ & results*/      # Earlier run artifacts and ablations
│   └── report_figs/                  # Publication figures and diagnostic plots (including oracle_cap.png)
├── IEEE_Paper_LaTeX/                 # IEEE conference LaTeX source (main.tex + figures/)
├── IEEE_Paper_H2_MOF_RL.pdf          # Compiled IEEE paper
├── RL_End_Sem_Report_H2_MOF_Discovery.pdf  # Project report
├── Base_Paper_MetaBO_Volpp_ICLR2020.pdf    # Reference MetaBO paper (Volpp et al., ICLR 2020)
└── Anti_Codes/                       # Companion Google Colab CGCNN-ALBO active learning notebooks
```

---

## Getting Started

### Prerequisites

Tested on Python 3.13 (compatible with Python 3.10+). Install dependencies:

```bash
pip install numpy pandas scikit-learn scipy torch matplotlib tqdm
```

### 1. Full Reproducibility (Recommended — Kaggle / Jupyter Notebook)

Run [`H2_RL_Project/H2_MOF_RL_Kaggle_v5.ipynb`](H2_RL_Project/H2_MOF_RL_Kaggle_v5.ipynb) end-to-end (~1–1.5 hours on CPU):
- Automatically locates `H2_RL_Project/data/h2_structure_descriptors.csv` (or `analysis_data.tar.gz`).
- Trains `RL-Acq` (`120` PPO updates $\times 4$ rollouts) and `CA-Rainbow-D3QN` (`200` episodes).
- Evaluates all 10 methods across 4 validation seeds and 20 held-out test seeds at 20-min and 40-min CPU budgets.
- Regenerates `table0_validation.csv`, `table1_main_results.csv`, `table2_significance.csv`, and Figures 1–4.

### 2. Local Python Execution

Run from inside `H2_RL_Project/`:

```bash
cd H2_RL_Project
```

**Quick local validation of strategy-switching RL (`train2.py`):**

```bash
python _validate_local.py 20 rainbow
```

**Training and evaluating `RL-Acq` directly via `casa`:**

```python
import numpy as np
from casa.env2 import load_data, split_worlds, DualEnv
from casa.acq_rl import AcqAgent

X, Y, cost, thr, _ = load_data("data/h2_structure_descriptors.csv")
train_world, val_world, test_world = split_worlds(len(cost))

agent = AcqAgent(seed=0)
for u in range(120):
    rng = np.random.default_rng(u)
    budget = 1200.0 if u % 2 == 0 else 2400.0
    pool = rng.choice(train_world, 10000, replace=False)
    trajs = []
    for _ in range(4):
        env = DualEnv(X, Y, cost, thr, pool, budget_s=budget, batch=5, init_n=20, seed=u)
        trajs.append(agent.run_episode(env, rng))
    agent.update(trajs)

agent.save("agent_acq.pt")
```

**Earlier Single-Target (`CASA-D3QN-PER`) CLI Pipeline:**

```bash
python train.py d3qn_per 400
python evaluate.py
python analyze.py
```

---

## Citation & Authors

- **Authors:** Chandrika Pogiri, Suveetha Thirunavukkarasu
- **Faculty Guide:** Bharath K P
- **Institution:** Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Bengaluru, India

If you use this work or benchmark, please cite the accompanying manuscript (`IEEE_Paper_LaTeX/main.tex`) and the MetaBO base paper:

```bibtex
@inproceedings{volpp2020meta,
  title={Meta-Learning Acquisition Functions for Transfer Learning in Bayesian Optimization},
  author={Volpp, Michael and Fr{\"o}hlich, Lukas P. and Fischer, Kirsten and Doerr, Andreas and Falkner, Stefan and Hutter, Frank and Daniel, Christian},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2020}
}
```
