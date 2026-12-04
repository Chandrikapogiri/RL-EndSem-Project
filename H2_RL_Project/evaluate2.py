"""Evaluate every method on the held-out TEST world: identical pools, initial MOFs and budgets."""
import json
import numpy as np
import pandas as pd
from casa.env2 import load_data, split_worlds, DualEnv, ACTIONS, N_ACTIONS
from casa.agent2 import CFAgent
from train2 import CFG, VARIANTS, DATA_PATH, OUT

N_SEEDS = 20
BUDGETS = [1200.0, 2400.0]
AGENT_NAMES = {"vanilla_dqn": "Vanilla DQN (ablation)", "cf_d3qn": "Rainbow-D3QN + CER (ablation)",
               "rainbow": "CA-Rainbow-D3QN (proposed)"}
FIXED = {"Joint-PI (BO baseline)": 0, "Joint-PI/cost (cost-aware BO)": 1,
         "UCB, UG-weighted": 2, "UCB, UV-weighted": 3, "Joint-UCB": 4, "Uncertainty sampling": 5}


def run_episode(env, pol, rng):
    s, done, acts = env.reset(), False, []
    while not done:
        if pol == "Random":
            _, done = env.step_with_ranking(rng.permutation(len(env.cand))); continue
        a = pol if isinstance(pol, int) else (int(rng.integers(N_ACTIONS)) if pol == "RandomSwitch"
                                              else pol.act(s, greedy=True))
        s, _, done = env.step(a); acts.append(a)
    return acts


def eval_seed(sd, world="test"):
    X, Y, c, thr, _ = load_data(DATA_PATH)
    _, val_world, test_world = split_worlds(len(c))
    W = test_world if world == "test" else val_world
    methods = {"Random": "Random", **FIXED, "Random strategy switch": "RandomSwitch"}
    for v, name in AGENT_NAMES.items():
        ag = CFAgent(DualEnv.STATE_DIM, N_ACTIONS, **VARIANTS[v]); ag.load(f"{OUT}agent_{v}.pt")
        methods[name] = ag
    rows, curves = [], {}
    pool = np.random.default_rng(5000 + sd).choice(W, CFG["pool"], replace=False)
    for B in BUDGETS:
        for m, pol in methods.items():
            env = DualEnv(X, Y, c, thr, pool, B, CFG["batch"], CFG["init_n"], seed=7000 + sd)
            acts = run_episode(env, pol, np.random.default_rng(sd))
            Yq = np.array(env.q_y)
            rows.append(dict(world=world, method=m, budget_s=B, seed=sd, hits=env.hits, n_elite=env.n_top,
                             recall=env.hits / env.n_top, n_evals=len(env.q_idx), cpu_s=env.spent,
                             hits_per_cpu_h=env.hits / (env.spent / 3600),
                             precision=env.hits / len(env.q_idx),
                             best_UG=Yq[:, 0].max(), best_UV=Yq[:, 1].max(),
                             actions=json.dumps(np.bincount(acts, minlength=N_ACTIONS).tolist())))
            curves.setdefault(f"{world}|{int(B)}|{m}", []).append([list(map(float, p)) for p in env.curve])
    return rows, curves
