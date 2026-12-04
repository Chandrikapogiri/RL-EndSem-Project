"""Dueling Double DQN with Prioritized Experience Replay (D3QN-PER).

The agent does NOT pick a MOF directly. Every round it picks which acquisition
strategy (Greedy / UCB / EI / cost-aware EI / exploration) to use for the next
batch, based on the current search state. This is the 'strategy scheduling'
idea of the proposed CASA-D3QN method.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    def __init__(self, sdim, adim, hidden=128, dueling=True):
        super().__init__()
        self.dueling = dueling
        self.body = nn.Sequential(nn.Linear(sdim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        if dueling:
            self.V = nn.Linear(hidden, 1)
            self.A = nn.Linear(hidden, adim)
        else:
            self.Q = nn.Linear(hidden, adim)

    def forward(self, s):
        h = self.body(s)
        if self.dueling:
            a = self.A(h)
            return self.V(h) + a - a.mean(1, keepdim=True)
        return self.Q(h)


class Replay:
    """Proportional prioritized replay (alpha=0 gives uniform replay)."""

    def __init__(self, cap, sdim, alpha=0.6):
        self.cap, self.alpha, self.n, self.p = cap, alpha, 0, 0
        self.s = np.zeros((cap, sdim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(cap, np.int64); self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32); self.pr = np.zeros(cap, np.float64)

    def add(self, s, a, r, s2, d):
        i = self.p
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.pr[i] = self.pr[: self.n].max() if self.n else 1.0
        self.p = (self.p + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, k, beta):
        P = self.pr[: self.n] ** self.alpha; P /= P.sum()
        idx = np.random.choice(self.n, k, p=P)
        w = (self.n * P[idx]) ** (-beta); w /= w.max()
        return idx, w.astype(np.float32)

    def update(self, idx, td):
        self.pr[idx] = np.abs(td) + 1e-3


class D3QNAgent:
    def __init__(self, sdim, adim, double=True, dueling=True, per=True,
                 gamma=0.95, lr=5e-4, seed=0):
        torch.manual_seed(seed); np.random.seed(seed)
        self.adim, self.gamma, self.double, self.per = adim, gamma, double, per
        self.q = QNet(sdim, adim, dueling=dueling)
        self.qt = QNet(sdim, adim, dueling=dueling)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = Replay(20000, sdim, alpha=0.6 if per else 0.0)
        self.steps, self.losses = 0, []

    def act(self, s, eps=0.0):
        if np.random.rand() < eps:
            return np.random.randint(self.adim)
        with torch.no_grad():
            return int(self.q(torch.tensor(s)[None]).argmax())

    def learn(self, batch=64, beta=0.4):
        if self.buf.n < 200:
            return
        idx, w = self.buf.sample(batch, beta if self.per else 0.0)
        b = self.buf
        s, a, r = torch.tensor(b.s[idx]), torch.tensor(b.a[idx]), torch.tensor(b.r[idx])
        s2, d = torch.tensor(b.s2[idx]), torch.tensor(b.d[idx])
        q = self.q(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(1, keepdim=True)
                q2 = self.qt(s2).gather(1, a2).squeeze(1)
            else:
                q2 = self.qt(s2).max(1).values
            tgt = r + self.gamma * (1 - d) * q2
        td = (q - tgt)
        loss = (torch.tensor(w) * F.smooth_l1_loss(q, tgt, reduction="none")).mean()
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0); self.opt.step()
        self.buf.update(idx, td.detach().numpy())
        self.steps += 1; self.losses.append(float(loss))
        if self.steps % 200 == 0:
            self.qt.load_state_dict(self.q.state_dict())

    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path)); self.qt.load_state_dict(self.q.state_dict())
