"""CF-D3QN: Dueling Double DQN + Prioritized Replay + n-step returns + Noisy exploration
+ Counterfactual Experience Replay (CER).

CER: during training (train-world MOFs only) the environment can tell how many elite MOFs
EVERY strategy would have found in the current round. The agent stores this reward vector
and updates the Q-value of all actions at once, which strongly reduces the variance of
learning compared with updating only the action that was taken.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorised Gaussian noisy layer (Fortunato et al., 2018)."""
    def __init__(self, i, o, s0=0.5):
        super().__init__()
        self.i, self.o = i, o
        self.wm = nn.Parameter(torch.empty(o, i).uniform_(-1 / i ** .5, 1 / i ** .5))
        self.ws = nn.Parameter(torch.full((o, i), s0 / i ** .5))
        self.bm = nn.Parameter(torch.empty(o).uniform_(-1 / i ** .5, 1 / i ** .5))
        self.bs = nn.Parameter(torch.full((o,), s0 / i ** .5))
        self.noisy = True

    def forward(self, x):
        if not self.noisy:
            return F.linear(x, self.wm, self.bm)
        f = lambda t: t.sign() * t.abs().sqrt()
        ei, eo = f(torch.randn(self.i)), f(torch.randn(self.o))
        return F.linear(x, self.wm + self.ws * torch.outer(eo, ei), self.bm + self.bs * eo)


class QNet(nn.Module):
    def __init__(self, sdim, adim, h=128, dueling=True, noisy=True):
        super().__init__()
        L = NoisyLinear if noisy else nn.Linear
        self.dueling = dueling
        self.body = nn.Sequential(nn.Linear(sdim, h), nn.LayerNorm(h), nn.ReLU(),
                                  nn.Linear(h, h), nn.ReLU())
        self.A = L(h, adim)
        self.V = L(h, 1) if dueling else None

    def set_noisy(self, flag):
        for m in self.modules():
            if isinstance(m, NoisyLinear): m.noisy = flag

    def forward(self, s):
        h = self.body(s)
        a = self.A(h)
        return self.V(h) + a - a.mean(1, keepdim=True) if self.dueling else a


class Replay:
    def __init__(self, cap, sdim, adim, alpha):
        self.cap, self.alpha, self.n, self.p = cap, alpha, 0, 0
        self.s = np.zeros((cap, sdim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(cap, np.int64); self.R = np.zeros((cap, adim), np.float32)
        self.g = np.zeros(cap, np.float32); self.pr = np.ones(cap); self.e = np.zeros(cap, np.int64)

    def add(self, s, a, R, s2, g, e=0):
        i = self.p
        self.e[i] = e
        self.s[i], self.a[i], self.R[i], self.s2[i], self.g[i] = s, a, R, s2, g
        self.pr[i] = self.pr[: self.n].max() if self.n else 1.0
        self.p = (self.p + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, k, beta):
        P = self.pr[: self.n] ** self.alpha; P /= P.sum()
        idx = np.random.choice(self.n, k, p=P)
        w = (self.n * P[idx]) ** (-beta); w /= w.max()
        return idx, torch.tensor(w, dtype=torch.float32)


class CFAgent:
    """Flags allow the ablations: cer / per / noisy / dueling / double / nstep."""
    def __init__(self, sdim, adim, cer=True, per=True, noisy=True, dueling=True, double=True,
                 nstep=3, gamma=0.9, lr=3e-4, seed=0, hexp=0.0, margin=0.5):
        torch.manual_seed(seed); np.random.seed(seed)
        self.adim, self.gamma, self.cer, self.per, self.double = adim, gamma, cer, per, double
        self.noisy, self.nstep = noisy, nstep
        self.hexp, self.margin = hexp, margin   # hindsight-expert margin loss weight
        self.q, self.qt = QNet(sdim, adim, dueling=dueling, noisy=noisy), QNet(sdim, adim, dueling=dueling, noisy=noisy)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = Replay(30000, sdim, adim, 0.6 if per else 0.0)
        self.traj, self.steps, self.losses = [], 0, []

    def act(self, s, eps=0.0, greedy=False):
        if not greedy and not self.noisy and np.random.rand() < eps:
            return np.random.randint(self.adim)
        self.q.set_noisy(not greedy)
        with torch.no_grad():
            a = int(self.q(torch.tensor(s)[None]).argmax())
        self.q.set_noisy(True)
        return a

    # ---- n-step bookkeeping: reward vector of first step + discounted taken rewards after it
    def remember(self, s, a, rvec, s2, done):
        self.traj.append((s, a, np.asarray(rvec, np.float32), s2))
        if len(self.traj) >= self.nstep or done:
            while self.traj:
                self._push(done)
                if not done: break

    def _push(self, done):
        n = min(self.nstep, len(self.traj))
        s, a, R, _ = self.traj[0]
        e = int(np.argmax(R))            # hindsight-best strategy of this round
        R = R.copy() if self.cer else np.eye(self.adim, dtype=np.float32)[a] * R[a]
        extra = sum(self.gamma ** k * self.traj[k][2][self.traj[k][1]] for k in range(1, n))
        R = R + extra
        s2 = self.traj[n - 1][3]
        g = 0.0 if (done and n == len(self.traj)) else self.gamma ** n
        self.buf.add(s, a, R, s2, g, e)
        self.traj.pop(0)

    def learn(self, batch=64, beta=0.4):
        if self.buf.n < 300: return
        b = self.buf
        idx, w = b.sample(batch, beta if self.per else 0.0)
        s, a = torch.tensor(b.s[idx]), torch.tensor(b.a[idx])
        R, s2, g = torch.tensor(b.R[idx]), torch.tensor(b.s2[idx]), torch.tensor(b.g[idx])
        q = self.q(s)
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(1, keepdim=True); nxt = self.qt(s2).gather(1, a2).squeeze(1)
            else:
                nxt = self.qt(s2).max(1).values
            T = R + (g * nxt)[:, None]                       # target for every action
        if self.cer:
            mask = torch.full_like(q, 0.5); mask[torch.arange(len(a)), a] = 1.0
        else:
            mask = torch.zeros_like(q); mask[torch.arange(len(a)), a] = 1.0
        el = F.smooth_l1_loss(q, T, reduction="none") * mask
        loss = (w * el.sum(1)).mean()
        if self.hexp > 0:   # large-margin loss: rank the hindsight-best strategy highest
            e = torch.tensor(b.e[idx])
            l = torch.full_like(q, self.margin); l[torch.arange(len(e)), e] = 0.0
            loss = loss + self.hexp * ((q + l).max(1).values - q.gather(1, e[:, None]).squeeze(1)).mean()
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0); self.opt.step()
        td = (q - T).gather(1, a[:, None]).squeeze(1).abs().detach().numpy()
        b.pr[idx] = td + 1e-3
        self.steps += 1; self.losses.append(float(loss.detach()))
        if self.steps % 250 == 0:
            self.qt.load_state_dict(self.q.state_dict())

    def save(self, p): torch.save(self.q.state_dict(), p)
    def load(self, p): self.q.load_state_dict(torch.load(p)); self.qt.load_state_dict(self.q.state_dict())
