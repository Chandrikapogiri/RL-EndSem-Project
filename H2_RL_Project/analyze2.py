"""All tables and figures are computed ONLY from results2/eval_runs.csv, curves.json and trainlogs."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from casa.env2 import ACTIONS

PROPOSED = "CA-Rainbow-D3QN (proposed)"


def analyze(OUT):
    full = pd.read_csv(OUT + "eval_runs.csv")
    v = full[full.world == "val"]
    if len(v):
        vt = (v.groupby(["budget_s", "method"]).recall.mean().unstack(0) * 100).round(2)
        vt.to_csv(OUT + "table0_validation.csv")
        print("TABLE 0: VALIDATION recall (%) (for model selection only)", vt.to_string(), sep=chr(10))
    df = full[full.world == "test"]
    # ---------- Table 1: main results
    tabs = []
    for B, g in df.groupby("budget_s"):
        t = g.groupby("method").agg(recall_mean=("recall", "mean"), recall_std=("recall", "std"),
                                    precision=("precision", "mean"), hits_per_cpu_h=("hits_per_cpu_h", "mean"),
                                    n_evals=("n_evals", "mean"))
        t[["recall_mean", "recall_std", "precision"]] *= 100
        t.insert(0, "budget_min", int(B / 60))
        tabs.append(t.sort_values("recall_mean", ascending=False).round(2))
    main = pd.concat(tabs); main.to_csv(OUT + "table1_main_results.csv")
    print("TABLE 1: elite-MOF recall (%) on held-out MOFs, 20 seeds\n", main.to_string(), "\n")

    # ---------- Table 2: paired Wilcoxon, Holm correction
    st = []
    for B, g in df.groupby("budget_s"):
        p = g[g.method == PROPOSED].sort_values("seed").recall.values
        res = []
        for m in g.method.unique():
            if m == PROPOSED: continue
            o = g[g.method == m].sort_values("seed").recall.values; d = p - o
            pv = wilcoxon(p, o).pvalue if np.any(d != 0) else 1.0
            res.append(dict(budget_min=int(B / 60), vs=m, mean_gain_pct=100 * d.mean(), wins=int((d > 0).sum()),
                            ties=int((d == 0).sum()), losses=int((d < 0).sum()), p=pv,
                            cohens_dz=d.mean() / (d.std(ddof=1) + 1e-12)))
        res.sort(key=lambda r: r["p"]); k = len(res)
        for i, r in enumerate(res):
            r["p_holm"] = min(1.0, max(x["p"] * (k - j) for j, x in enumerate(res[: i + 1])))
        st += res
    st = pd.DataFrame(st).round(4); st.to_csv(OUT + "table2_significance.csv", index=False)
    print("TABLE 2: proposed vs each method (paired Wilcoxon, Holm-corrected)\n", st.to_string(), "\n")

    # ---------- Figure 1: discovery curves
    curves = json.load(open(OUT + "curves.json"))
    show = ["Random", "Uncertainty sampling", "Joint-UCB", "UCB, UG-weighted", "Joint-PI (BO baseline)",
            "Joint-PI/cost (cost-aware BO)", "Rainbow-D3QN + CER (ablation)", PROPOSED]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, B in zip(axs, sorted(df.budget_s.unique())):
        grid = np.linspace(0, B, 121)
        for m in show:
            ys = np.array([np.interp(grid, np.array(cv)[:, 0], np.array(cv)[:, 1]) for cv in curves[f"test|{int(B)}|{m}"]])
            mu, se = ys.mean(0), ys.std(0) / np.sqrt(len(ys))
            ax.plot(grid / 60, mu, lw=3 if m == PROPOSED else 1.5, label=m)
            ax.fill_between(grid / 60, mu - 1.96 * se, mu + 1.96 * se, alpha=0.12)
        ax.set_xlabel("CPU time spent on GCMC simulation (min)"); ax.set_ylabel("Elite MOFs found")
        ax.set_title(f"Budget {int(B/60)} CPU-min (mean, 95% CI, held-out MOFs)")
    axs[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT + "fig1_discovery_curves.png", dpi=150); plt.close()

    # ---------- Figure 2: training curves
    plt.figure(figsize=(8, 4.5))
    for v, nm in [("vanilla_dqn", "Vanilla DQN"), ("cf_d3qn", "Rainbow-D3QN + CER"), ("rainbow", "CA-Rainbow-D3QN (proposed)")]:
        try: log = pd.DataFrame(json.load(open(OUT + f"trainlog_{v}.json")))
        except FileNotFoundError: continue
        plt.plot(log.ep, log.recall.rolling(25, min_periods=1).mean() * 100, label=nm)
    plt.xlabel("Training episode (train-world MOFs)"); plt.ylabel("Elite recall (%), 25-ep avg")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT + "fig2_training_curves.png", dpi=150); plt.close()

    # ---------- Figure 3: bar chart
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for ax, B in zip(axs, sorted(df.budget_s.unique())):
        g = df[df.budget_s == B].groupby("method").recall.agg(["mean", "std"]).sort_values("mean") * 100
        ax.barh(g.index, g["mean"], xerr=g["std"], color=["#b5332e" if m == PROPOSED else "#7a8ca5" for m in g.index])
        ax.set_xlabel("Elite-MOF recall (%)"); ax.set_title(f"Budget {int(B/60)} CPU-min")
    plt.tight_layout(); plt.savefig(OUT + "fig3_recall_bars.png", dpi=150); plt.close()

    # ---------- Figure 4: learned strategy schedule (what the agent does over the search)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for ax, B in zip(axs, sorted(df.budget_s.unique())):
        a = df[(df.method == PROPOSED) & (df.budget_s == B)].actions.apply(json.loads)
        cnt = np.sum(np.stack(a.values), 0)
        ax.bar(ACTIONS, cnt / cnt.sum() * 100, color="#b5332e"); ax.set_ylabel("% of rounds")
        ax.set_title(f"Strategies chosen by CA-Rainbow-D3QN, budget {int(B/60)} min"); ax.tick_params(axis="x", rotation=25)
    plt.tight_layout(); plt.savefig(OUT + "fig4_strategy_usage.png", dpi=150); plt.close()
    return main, st
