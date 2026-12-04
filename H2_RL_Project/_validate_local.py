import sys, os, numpy as np, time
os.makedirs("results2", exist_ok=True)
import train2
from casa.env2 import *
EPS = int(sys.argv[1]); VAR = sys.argv[2] if len(sys.argv) > 2 else "cf_d3qn"
t = time.time()
ag = train2.train(VAR, EPS, verbose=False)
print("train min", (time.time() - t) / 60, flush=True)
X, Y, c, thr, _ = load_data("data/h2_structure_descriptors.csv"); tr, te, _test_unused = split_worlds(len(c))
for B in [1200.0, 2400.0]:
    res = {k: [] for k in ["agent", "Joint-PI", "Joint-PI/cost", "UCB-UG-weighted"]}
    for sd in range(8):
        pool = np.random.default_rng(5000 + sd).choice(te, 10000, replace=False)
        for k in res:
            env = DualEnv(X, Y, c, thr, pool, B, 5, 20, seed=7000 + sd); s = env.reset(); done = False
            while not done:
                a = ag.act(s, greedy=True) if k == "agent" else ACTIONS.index(k)
                s, _, done = env.step(a)
            res[k].append(env.hits / env.n_top)
    print(VAR, B, {k: round(np.mean(v) * 100, 1) for k, v in res.items()}, flush=True)
