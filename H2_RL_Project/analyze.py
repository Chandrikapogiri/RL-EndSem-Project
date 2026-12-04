"""Build every table and figure ONLY from the CSV/JSON files written by train.py and evaluate.py."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from casa.env import ACTIONS

R = "results/"
PROPOSED = "CASA-D3QN-PER (proposed)"
df = pd.read_csv(R + "eval_runs.csv")
order = df.groupby("method").recall.mean().sort_values().index.tolist()

# ---------------- Table 1: main results at every budget
tabs = []
for B, g in df.groupby("budget_s"):
    t = g.groupby("method").agg(recall_mean=("recall", "mean"), recall_std=("recall", "std"),
                                hits_per_cpu_h=("hits_per_cpu_h", "mean"),
                                n_evals=("n_evals", "mean"), mean_top10=("mean_top10", "mean"))
    t["recall_mean"] *= 100; t["recall_std"] *= 100
    t.insert(0, "budget_s", int(B))
    tabs.append(t.sort_values("recall_mean", ascending=False).round(2))
main = pd.concat(tabs)
main.to_csv(R + "table_main_results.csv")
print(main.to_string())

# ---------------- Table 2: paired Wilcoxon tests (proposed vs each method), Holm corrected
st = []
for B, g in df.groupby("budget_s"):
    p = g[g.method == PROPOSED].sort_values("seed").recall.values
    res = []
    for m in g.method.unique():
        if m == PROPOSED: continue
        o = g[g.method == m].sort_values("seed").recall.values
        d = p - o
        pv = wilcoxon(p, o).pvalue if np.any(d != 0) else 1.0
        res.append(dict(budget_s=int(B), vs=m, mean_diff_pct=100 * d.mean(),
                        wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                        p=pv, cohens_dz=d.mean() / (d.std(ddof=1) + 1e-12)))
    res.sort(key=lambda r: r["p"])
    k = len(res)
    for i, r in enumerate(res):
        r["p_holm"] = min(1.0, max(r2["p"] * (k - j) for j, r2 in enumerate(res[: i + 1])))
    st += res
st = pd.DataFrame(st).round(4)
st.to_csv(R + "table_significance.csv", index=False)
print(st.to_string())

# ---------------- Figure 1: discovery curves (budget 1200 s)
curves = json.load(open(R + "curves.json"))
grid = np.linspace(0, 1200, 121)
plt.figure(figsize=(8, 5))
show = ["Random", "Uncertainty sampling", "GP-UCB-style UCB", "EI", "Cost-weighted EI",
        "Greedy", "D3QN (ablation)", PROPOSED]
for m in show:
    ys = []
    for cv in curves[m]:
        cv = np.array(cv)
        ys.append(np.interp(grid, cv[:, 0], cv[:, 1], right=cv[-1, 1]))
    ys = np.array(ys); mu = ys.mean(0); se = ys.std(0) / np.sqrt(len(ys))
    lw = 3 if m == PROPOSED else 1.5
    plt.plot(grid / 60, mu, lw=lw, label=m); plt.fill_between(grid / 60, mu - 1.96 * se, mu + 1.96 * se, alpha=0.15)
plt.xlabel("Simulation CPU time spent (minutes)"); plt.ylabel("Top-1% MOFs found")
plt.title("Discovery curves on held-out MOFs (mean, 95% CI, 20 seeds)")
plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(R + "fig_discovery_curves.png", dpi=150)

# ---------------- Figure 2: training curves
plt.figure(figsize=(8, 4.5))
for v, name in [("dqn", "DQN"), ("d3qn", "D3QN"), ("d3qn_per", "D3QN-PER (proposed)")]:
    log = pd.DataFrame(json.load(open(R + f"trainlog_{v}.json")))
    plt.plot(log.ep, log.recall.rolling(30, min_periods=1).mean() * 100, label=name)
plt.xlabel("Training episode"); plt.ylabel("Top-1% recall (%), 30-ep moving avg")
plt.title("RL training on the train-world MOFs"); plt.legend(); plt.tight_layout()
plt.savefig(R + "fig_training_curves.png", dpi=150)

# ---------------- Figure 3: recall bar chart at 1200 s
g = df[df.budget_s == 1200].groupby("method").recall.agg(["mean", "std"]).sort_values("mean") * 100
plt.figure(figsize=(8, 5))
cols = ["#b5332e" if m == PROPOSED else "#7a8ca5" for m in g.index]
plt.barh(g.index, g["mean"], xerr=g["std"], color=cols)
plt.xlabel("Top-1% recall (%) at 20 CPU-minute budget"); plt.tight_layout()
plt.savefig(R + "fig_recall_bar.png", dpi=150)

# ---------------- Figure 4: which strategies the agent chooses
a = df[(df.method == PROPOSED) & (df.budget_s == 1200)].actions.apply(json.loads)
cnt = np.sum(np.stack(a.values), 0)
plt.figure(figsize=(7, 4)); plt.bar(ACTIONS, cnt / cnt.sum() * 100, color="#b5332e")
plt.ylabel("% of rounds"); plt.title("Strategies selected by CASA-D3QN-PER"); plt.xticks(rotation=20)
plt.tight_layout(); plt.savefig(R + "fig_action_usage.png", dpi=150)
print("figures written")
