"""Dual-target (gravimetric + volumetric H2) cost-aware MOF discovery environment.

Elite MOF = in the top-10% of BOTH gravimetric uptake (UG, wt.%) and volumetric uptake
(UV, g/L) of the whole database (~0.3% of MOFs). Selecting a MOF reveals both values
and costs its real GCMC runtime from a fixed CPU-time budget.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor

FEATURES = ["Density", "GSA", "VSA", "VF", "PV", "LCD", "PLD", "avg_metal_cn", "max_metal_cn"]

ACTIONS = ["Joint-PI", "Joint-PI/cost", "UCB-UG-weighted", "UCB-UV-weighted",
           "Joint-UCB", "MaxUncertainty"]
N_ACTIONS = len(ACTIONS)


def load_data(path, q=0.90):
    d = pd.read_csv(path)
    d.columns = d.columns.str.strip()
    X = d[FEATURES].copy()
    X["log_atoms"] = np.log(d["total_atoms"])
    m = d["metal_elements"].fillna("none")
    for metal in ["Zn", "Cu", "Zr"]:
        X["metal_" + metal] = (m == metal).astype(float)
    X = X.fillna(X.median())
    X = ((X - X.mean()) / (X.std() + 1e-9)).values.astype(np.float32)
    ug, uv = d["UG at TPS"].values, d["UV at TPS"].values
    thr = (np.quantile(ug, q), np.quantile(uv, q))      # fixed, database-level DOE-style targets
    Y = np.stack([ug, uv], 1).astype(np.float64)
    return X, Y, d["runtime_seconds"].values.astype(np.float64), thr, d["Name"].values


def split_worlds(n, seed=0):
    """Disjoint MOF sets: train 50% (RL training), validation 25% (tuning), test 25% (final results)."""
    perm = np.random.default_rng(seed).permutation(n)
    return perm[: n // 2], perm[n // 2: 3 * n // 4], perm[3 * n // 4:]


class Oracle:
    """Hidden labels; values are revealed only for queried indices."""
    def __init__(self, Y, cost):
        self._Y, self._c = Y, cost

    def query(self, i):
        return self._Y[i], self._c[i]


def _forest(seed, n=40):
    return ExtraTreesRegressor(n_estimators=n, max_features=0.7, random_state=seed, n_jobs=1)


def _pred(model, X):
    P = np.stack([t.predict(X) for t in model.estimators_])
    return P.mean(0), P.std(0) + 1e-3


class DualEnv:
    STATE_DIM = 13 + N_ACTIONS

    def __init__(self, X, Y, cost, thr, pool_idx, budget_s=1200.0, batch=5, init_n=20, seed=0):
        self.X, self.Y, self.c = X[pool_idx], Y[pool_idx], cost[pool_idx]
        self.thr = np.array(thr)
        self.budget, self.batch, self.init_n, self.seed = budget_s, batch, init_n, seed
        self._elite = (self.Y[:, 0] >= thr[0]) & (self.Y[:, 1] >= thr[1])   # hidden
        self.n_top = int(self._elite.sum())

    def reset(self):
        rng = np.random.default_rng(self.seed)
        self.oracle = Oracle(self.Y, self.c)
        if hasattr(self, "_chat_all"): del self._chat_all
        self.q_idx, self.q_y, self.q_c = [], [], []
        self.spent, self.hits, self.round = 0.0, 0, 0
        self.hit_hist, self.last_action, self.last_err = [], -1, 0.0
        self.curve = []
        for i in rng.choice(len(self.c), self.init_n, replace=False):
            self._evaluate(i)
        self.curve.append((self.spent, self.hits))
        self.init_spent = self.spent
        self._refit()
        return self.state()

    def _evaluate(self, i):
        yv, cv = self.oracle.query(i)
        self.q_idx.append(int(i)); self.q_y.append(yv); self.q_c.append(cv)
        self.spent += cv
        h = int(self._elite[i]); self.hits += h
        return h

    def _refit(self):
        Xq, Yq = self.X[self.q_idx], np.array(self.q_y)
        mask = np.ones(len(self.c), bool); mask[self.q_idx] = False
        self.cand = np.where(mask)[0]
        Xc = self.X[self.cand]
        self.scale = Yq.std(0) + 1e-6
        self.mu, self.sd = np.zeros((len(Xc), 2)), np.zeros((len(Xc), 2))
        for k in range(2):   # separate surrogate for UG and for UV
            f = _forest(self.seed + 31 * self.round + k, 40).fit(Xq, Yq[:, k])
            self.mu[:, k], self.sd[:, k] = _pred(f, Xc)
        # cost model is refit every 3 rounds (runtime is noisy and changes slowly)
        if self.round % 3 == 0 or not hasattr(self, "_chat_all"):
            fc = _forest(self.seed + 7 + 31 * self.round, 20).fit(Xq, np.log(self.q_c))
            self._chat_all = np.exp(fc.predict(self.X))
        self.chat = self._chat_all[self.cand]
        z = (self.mu - self.thr) / self.sd
        self.pk = norm.cdf(z)                          # P(each target met)
        self.pj = self.pk[:, 0] * self.pk[:, 1]        # P(elite)
        self.zs = (self.mu - self.thr) / self.scale     # standardized margins

    def scores(self, a):
        zs, s = self.zs, self.sd / self.scale
        if a == 0: return self.pj
        if a == 1: return self.pj / self.chat
        if a == 2: return np.minimum(zs[:, 0] + 2 * s[:, 0], 0.5 * (zs[:, 1] + 2 * s[:, 1]))
        if a == 3: return np.minimum(0.5 * (zs[:, 0] + 2 * s[:, 0]), zs[:, 1] + 2 * s[:, 1])
        if a == 4: return np.minimum(zs[:, 0] + 2 * s[:, 0], zs[:, 1] + 2 * s[:, 1])
        if a == 5: return s.sum(1)
        raise ValueError(a)

    def step_with_ranking(self, order, action=-1):
        before, taken, errs = self.hits, 0, []
        for j in order:
            if taken == self.batch or self.spent >= self.budget:
                break
            i = self.cand[j]
            errs.append(np.abs((self.mu[j] - self.Y[i]) / self.scale).mean())
            self._evaluate(i); taken += 1
        r = self.hits - before
        self.last_err = float(np.mean(errs)) if errs else 0.0
        self.hit_hist.append(r); self.last_action = action; self.round += 1
        self.curve.append((min(self.spent, self.budget), self.hits))
        done = self.spent >= self.budget or len(self.cand) <= self.batch
        if not done:
            self._refit()
        return r, done

    def batch_hits(self, a, with_cost=False):
        """Counterfactual: elite hits (and CPU cost) strategy `a` WOULD get this round.
        Used only during training on the train world."""
        order = np.argsort(-self.scores(a))
        spent, h = self.spent, 0
        for j in order[: self.batch]:
            if spent >= self.budget: break
            i = self.cand[j]; spent += self.c[i]; h += int(self._elite[i])
        return (h, spent - self.spent) if with_cost else h

    def hit_rate(self):
        """Elite hits per CPU-second so far after the random start (opportunity cost of time)."""
        h = sum(self.hit_hist); t = self.spent - self.init_spent
        return (h + 1.0) / (t + 60.0)

    def step(self, a):
        r, done = self.step_with_ranking(np.argsort(-self.scores(a)), a)
        return self.state(), float(r), done

    def state(self):
        h = self.hit_hist
        top = np.argsort(-self.pj)[:20]
        Yq = np.array(self.q_y)
        best_margin = ((Yq - self.thr) / self.scale).min(1).max()
        s = [1 - self.spent / self.budget,
             len(self.q_idx) / 200.0,
             self.hits / 20.0,
             (h[-1] / self.batch) if h else 0.0,
             (np.mean(h[-4:]) / self.batch) if h else 0.0,
             self.last_err,
             self.pj[top].mean(),
             self.pj[top[:5]].mean(),
             (self.pj > 0.5).sum() / 50.0,
             (self.sd[top] / self.scale).mean(),
             np.log(self.chat[top].mean()) / 4.0,
             best_margin,
             self.zs[top].mean(0)[0] - self.zs[top].mean(0)[1]]
        oh = np.zeros(N_ACTIONS)
        if self.last_action >= 0: oh[self.last_action] = 1
        return np.concatenate([s, oh]).astype(np.float32)
