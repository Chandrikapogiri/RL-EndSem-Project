"""Data loading, surrogate model and the cost-aware MOF discovery environment.

Task: from a pool of MOFs, choose which ones to "simulate" (reveal true H2 uptake)
under a fixed CPU-time budget, so as to find as many top-1% MOFs as possible.
True uptake and true runtime are hidden inside the Oracle and are revealed only
for MOFs that have been selected.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor

FEATURES = ["Density", "GSA", "VSA", "VF", "PV", "LCD", "PLD",
            "avg_metal_cn", "max_metal_cn"]
TARGET = "UG at TPS"
COST = "runtime_seconds"

ACTIONS = ["Greedy", "UCB", "EI", "EI/cost", "EI/sqrt(cost)", "MaxUncertainty"]
N_ACTIONS = len(ACTIONS)


def load_data(path):
    d = pd.read_csv(path)
    d.columns = d.columns.str.strip()
    X = d[FEATURES].copy()
    X["log_atoms"] = np.log(d["total_atoms"])
    m = d["metal_elements"].fillna("none")
    for metal in ["Zn", "Cu", "Zr"]:
        X["metal_" + metal] = (m == metal).astype(float)
    X = X.fillna(X.median())
    X = (X - X.mean()) / (X.std() + 1e-9)
    return (X.values.astype(np.float32), d[TARGET].values.astype(np.float64),
            d[COST].values.astype(np.float64), d["Name"].values)


def split_worlds(n, seed=0):
    """Disjoint MOF sets: 'train world' for RL training, 'test world' for evaluation."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return perm[: n // 2], perm[n // 2:]


class Oracle:
    """Holds the hidden labels. Only reveals values for indices that are queried."""

    def __init__(self, y, cost):
        self._y, self._c = y, cost
        self.revealed = set()

    def query(self, idx):
        self.revealed.add(int(idx))
        return self._y[idx], self._c[idx]


class Surrogate:
    """Extra-Trees ensemble: mean = average of trees, uncertainty = spread of trees."""

    def __init__(self, seed, n_trees=40):
        self.m = ExtraTreesRegressor(n_estimators=n_trees, max_features=0.7,
                                     min_samples_leaf=1, random_state=seed, n_jobs=1)

    def fit(self, X, y):
        self.m.fit(X, y)

    def predict(self, X):
        P = np.stack([t.predict(X) for t in self.m.estimators_])
        return P.mean(0), P.std(0) + 1e-3


class DiscoveryEnv:
    def __init__(self, X, y, cost, pool_idx, budget_s=3600.0, batch=10,
                 init_n=30, seed=0, top_frac=0.01):
        self.X, self.pool = X[pool_idx], pool_idx
        self.y_all, self.c_all = y[pool_idx], cost[pool_idx]
        self.budget, self.batch, self.init_n = budget_s, batch, init_n
        self.seed = seed
        thr = np.quantile(self.y_all, 1 - top_frac)
        self._is_top = self.y_all >= thr                 # evaluation only, hidden
        self.n_top = int(self._is_top.sum())

    # ---------------------------------------------------------------- core
    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.oracle = Oracle(self.y_all, self.c_all)
        self.q_idx, self.q_y, self.q_c = [], [], []
        self.spent, self.hits, self.round = 0.0, 0, 0
        self.hit_hist, self.last_action, self.last_mae = [], -1, 0.0
        self.curve = []                                 # (cpu_seconds, hits)
        for i in self.rng.choice(len(self.y_all), self.init_n, replace=False):
            self._evaluate(i)
        self.curve.append((self.spent, self.hits))
        self._refit()
        return self.state()

    def _evaluate(self, i):
        yv, cv = self.oracle.query(i)
        self.q_idx.append(int(i)); self.q_y.append(yv); self.q_c.append(cv)
        self.spent += cv
        h = int(self._is_top[i])
        self.hits += h
        return h

    def _refit(self):
        Xq = self.X[self.q_idx]
        self.sur = Surrogate(self.seed + self.round)
        self.sur.fit(Xq, np.array(self.q_y))
        self.cmod = Surrogate(self.seed + 999 + self.round, n_trees=20)
        self.cmod.fit(Xq, np.log(np.array(self.q_c)))
        mask = np.ones(len(self.y_all), bool); mask[self.q_idx] = False
        self.cand = np.where(mask)[0]
        self.mu, self.sd = self.sur.predict(self.X[self.cand])
        self.chat = np.exp(self.cmod.predict(self.X[self.cand])[0])
        allv = np.concatenate([self.mu, np.array(self.q_y)])
        self.tau = np.quantile(allv, 0.99)            # estimated top-1% threshold
        z = (self.mu - self.tau) / self.sd
        self.ei = self.sd * norm.pdf(z) + (self.mu - self.tau) * norm.cdf(z)
        self.pi = norm.cdf(z)

    def scores(self, a):
        if a == 0: return self.mu
        if a == 1: return self.mu + 2.0 * self.sd
        if a == 2: return self.ei
        if a == 3: return self.ei / self.chat
        if a == 4: return self.ei / np.sqrt(self.chat)
        if a == 5: return self.sd
        raise ValueError(a)

    def step_with_ranking(self, order, action=-1):
        """Evaluate the next `batch` candidates from `order` (indices into self.cand)."""
        before = self.hits
        preds = []
        taken = 0
        for j in order:
            if taken == self.batch or self.spent >= self.budget:
                break
            i = self.cand[j]
            preds.append((self.mu[j], self.y_all[i]))
            self._evaluate(i)
            taken += 1
        r = self.hits - before
        self.last_mae = float(np.mean([abs(p - t) for p, t in preds])) if preds else 0.0
        self.hit_hist.append(r)
        self.last_action = action
        self.round += 1
        self.curve.append((min(self.spent, self.budget), self.hits))
        done = self.spent >= self.budget or len(self.cand) <= self.batch
        if not done:
            self._refit()
        return r, done

    def step(self, a):
        order = np.argsort(-self.scores(a))
        r, done = self.step_with_ranking(order, a)
        return self.state(), float(r), done

    # ---------------------------------------------------------------- state
    STATE_DIM = 12 + N_ACTIONS

    def state(self):
        ys = np.std(self.q_y) + 1e-6
        top_mu = np.argsort(-self.mu)[:20]
        top_ei = np.argsort(-self.ei)[:20]
        h = self.hit_hist
        s = [
            1 - self.spent / self.budget,
            len(self.q_idx) / 300.0,
            self.hits / 50.0,
            (h[-1] / self.batch) if h else 0.0,
            (np.mean(h[-3:]) / self.batch) if h else 0.0,
            self.last_mae / ys,
            self.sd[top_mu].mean() / ys,
            np.log(self.chat[top_mu].mean()) / 4.0,
            np.log(self.chat[top_ei].mean()) / 4.0,
            (self.mu > self.tau).mean() * 100,
            (max(self.q_y) - self.tau) / ys,
            self.pi[top_ei].mean(),
        ]
        oh = np.zeros(N_ACTIONS)
        if self.last_action >= 0:
            oh[self.last_action] = 1
        return np.concatenate([s, oh]).astype(np.float32)
