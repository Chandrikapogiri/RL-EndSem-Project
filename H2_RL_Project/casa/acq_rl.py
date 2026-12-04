"""Learned acquisition function (MetaBO-style) trained with PPO.

The policy scores every candidate MOF:  score_i = log P(elite)_i + MLP(f_i)
with the MLP's last layer initialised to zero, so the untrained policy == Joint-PI.
PPO then learns a residual correction from per-candidate features (predicted
uptakes, uncertainty, predicted CPU cost, remaining budget).
A batch of 5 MOFs is sampled without replacement (Plackett-Luce); evaluation is greedy.
"""
import numpy as np
import torch, torch.nn as nn

N_FEAT = 10


def cand_subset(env, rng=None, n_pj=400, n_ucb=100, n_cost=100, n_rand=50):
    """Candidate shortlist (indices into env.cand); always contains Joint-PI's top choices."""
    pj = env.pj
    sel = [np.argsort(-pj)[:n_pj], np.argsort(-env.scores(2))[:n_ucb], np.argsort(-pj / env.chat)[:n_cost]]
    if rng is not None and len(pj) > n_rand:
        sel.append(rng.choice(len(pj), n_rand, replace=False))
    return np.unique(np.concatenate(sel))


def features(env, idx):
    lpj = np.clip(np.log(env.pj[idx] + 1e-9), -20, 0)
    lpk = np.clip(np.log(env.pk[idx] + 1e-9), -20, 0)
    s = env.sd[idx] / env.scale
    lc = np.log(env.chat[idx]); lc = lc - lc.mean()
    b = np.full(len(idx), 1 - env.spent / env.budget)
    h = np.full(len(idx), env.hits / 20.0)
    f = np.column_stack([lpj / 10, lpk / 10, env.zs[idx], s, lc, b, h]).astype(np.float32)
    return f, lpj.astype(np.float64)   # float64: keeps Joint-PI's ordering when P(elite) ~ 1


class AcqPolicy(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, f, lpj):
        return lpj + self.net(f).squeeze(-1).double()


def pl_logprob(score, chosen):
    """log-probability of an ordered selection under Plackett-Luce."""
    mask = torch.zeros_like(score, dtype=torch.bool); lp = 0.0
    for c in chosen:
        lp = lp + score[c] - torch.logsumexp(score.masked_fill(mask, -1e9), 0)
        mask = mask.clone(); mask[c] = True
    return lp


class AcqAgent:
    def __init__(self, lr=1e-3, clip=0.2, epochs=4, temp=1.0, seed=0):
        torch.manual_seed(seed)
        self.pi = AcqPolicy(); self.opt = torch.optim.Adam(self.pi.parameters(), lr=lr)
        self.clip, self.epochs, self.temp = clip, epochs, temp

    @torch.no_grad()
    def choose(self, env, rng, greedy=False):
        idx = cand_subset(env, None if greedy else rng)
        f, lpj = features(env, idx)
        f, lpj = torch.from_numpy(f), torch.from_numpy(lpj)
        sc = self.pi(f, lpj)
        k = min(env.batch, len(idx))
        if greedy:
            ch = torch.argsort(-sc)[:k].tolist(); lp = 0.0
        else:
            g = -torch.log(-torch.log(torch.rand(len(idx), generator=None).clamp(1e-9, 1 - 1e-9)))
            ch = torch.argsort(-(sc / self.temp + g))[:k].tolist()   # Gumbel top-k == PL sampling
            lp = float(pl_logprob(sc / self.temp, ch))
        order = np.concatenate([idx[ch], np.setdiff1d(np.arange(len(env.cand)), idx[ch])])
        return order, (f, lpj, ch, lp)

    def run_episode(self, env, rng, greedy=False):
        env.reset(); done, traj = False, []
        while not done:
            order, rec = self.choose(env, rng, greedy)
            frac = env.spent / env.budget
            r, done = env.step_with_ranking(order)
            traj.append((rec, frac, r))
        return traj

    def update(self, trajs):
        """PPO on a group of episodes run on the SAME pool (group-relative baseline, like GRPO)."""
        G = []
        for tr in trajs:
            r = np.array([t[2] for t in tr], float); G.append((np.array([t[1] for t in tr]), r[::-1].cumsum()[::-1]))
        steps = []
        for k, tr in enumerate(trajs):
            fr, g = G[k]
            for t, (rec, frac, _) in enumerate(tr):
                base = np.mean([np.interp(frac, G[j][0], G[j][1]) for j in range(len(trajs))])
                steps.append((rec, g[t] - base))
        adv = np.array([s[1] for s in steps]); adv = adv / (adv.std() + 1e-6)
        loss_v = 0.0
        for _ in range(self.epochs):
            loss = 0.0
            for (rec, _), a in zip(steps, adv):
                f, lpj, ch, lp_old = rec
                lp = pl_logprob(self.pi(f, lpj) / self.temp, ch)
                ratio = torch.exp(lp - lp_old)
                loss = loss - torch.min(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a)
            loss = loss / len(steps)
            self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0); self.opt.step()
            loss_v = float(loss.detach())
        return loss_v

    def save(self, p): torch.save(self.pi.state_dict(), p)
    def load(self, p): self.pi.load_state_dict(torch.load(p))
