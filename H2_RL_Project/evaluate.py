"""Evaluate all methods on the held-out TEST world (MOFs never seen in RL training).

Every method gets the same pools, the same initial random MOFs and the same CPU budget.
Writes results/eval_runs.csv (one row per method x seed x budget) and results/curves.json.
"""
import json
import numpy as np
import pandas as pd
from casa.env import load_data, split_worlds, DiscoveryEnv, ACTIONS, N_ACTIONS
from casa.agent import D3QNAgent
from train import CFG, VARIANTS

N_SEEDS = 20
BUDGETS = [600.0, 1200.0, 2400.0]


def run(env, policy, rng):
    s, done, acts = env.reset(), False, []
    while not done:
        if policy == "Random":
            order = rng.permutation(len(env.cand))
            _, done = env.step_with_ranking(order); continue
        if isinstance(policy, int):
            a = policy
        elif policy == "RandomSwitch":
            a = int(rng.integers(N_ACTIONS))
        else:
            a = policy.act(s, 0.0)
        s, _, done = env.step(a); acts.append(a)
    return acts


def main():
    X, y, c, _ = load_data("data/h2_structure_descriptors.csv")
    _, test_world = split_worlds(len(y))
    agents = {}
    for v, name in [("dqn", "DQN (ablation)"), ("d3qn", "D3QN (ablation)"),
                    ("d3qn_per", "CASA-D3QN-PER (proposed)")]:
        ag = D3QNAgent(DiscoveryEnv.STATE_DIM, N_ACTIONS, **VARIANTS[v]); ag.load(f"results/agent_{v}.pt")
        agents[name] = ag
    methods = {"Random": "Random", "Greedy": 0, "GP-UCB-style UCB": 1, "EI": 2,
               "Cost-weighted EI": 3, "EI/sqrt(cost)": 4, "Uncertainty sampling": 5,
               "Random strategy switch": "RandomSwitch", **agents}
    rows, curves = [], {}
    for B in BUDGETS:
        for sd in range(N_SEEDS):
            pool = np.random.default_rng(5000 + sd).choice(test_world, CFG["pool"], replace=False)
            for m, pol in methods.items():
                env = DiscoveryEnv(X, y, c, pool, B, CFG["batch"], CFG["init_n"],
                                   seed=7000 + sd, top_frac=CFG["top_frac"])
                acts = run(env, pol, np.random.default_rng(sd))
                q = np.array(env.q_y)
                rows.append(dict(method=m, budget_s=B, seed=sd, hits=env.hits, n_top=env.n_top,
                                 recall=env.hits / env.n_top, n_evals=len(env.q_idx),
                                 cpu_s=env.spent, hits_per_cpu_h=env.hits / (env.spent / 3600),
                                 best_found=q.max(), mean_top10=np.sort(q)[-10:].mean(),
                                 actions=json.dumps(np.bincount(acts, minlength=N_ACTIONS).tolist())))
                if B == 1200.0:
                    curves.setdefault(m, []).append(env.curve)
            print(f"budget {B} seed {sd} done", flush=True)
    pd.DataFrame(rows).to_csv("results/eval_runs.csv", index=False)
    json.dump(curves, open("results/curves.json", "w"))


if __name__ == "__main__":
    main()
