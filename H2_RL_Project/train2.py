"""Train the RL variants on the TRAIN-world MOFs only."""
import json, time
import numpy as np
from casa.env2 import load_data, split_worlds, DualEnv, N_ACTIONS
from casa.agent2 import CFAgent

CFG = dict(pool=10000, batch=5, init_n=20, train_budgets=(1200.0, 2400.0))
VARIANTS = {
    # proposed: chosen on VALIDATION MOFs among the RL variants we tried
    "rainbow":     dict(cer=False, per=True,  noisy=True,  dueling=True,  double=True,  nstep=3),
    # ablation: + counterfactual replay + hindsight-expert margin loss
    "cf_d3qn":     dict(cer=True,  per=True,  noisy=True,  dueling=True,  double=True,  nstep=3, hexp=1.0),
    # ablation: plain DQN (no PER, no noisy nets, no dueling, no double, 1-step)
    "vanilla_dqn": dict(cer=False, per=False, noisy=False, dueling=False, double=False, nstep=1),
}
DATA_PATH = "data/h2_structure_descriptors.csv"
OUT = "results2/"


def train(variant, episodes=300, seed=0, verbose=True):
    from tqdm import tqdm
    X, Y, c, thr, _ = load_data(DATA_PATH)
    train_world, _, _ = split_worlds(len(c))
    ag = CFAgent(DualEnv.STATE_DIM, N_ACTIONS, seed=seed, **VARIANTS[variant])
    rng = np.random.default_rng(100 + seed)
    log, t0 = [], time.time()
    bar = tqdm(range(episodes), desc=variant, ncols=100, mininterval=1.0, disable=not verbose)
    for ep in bar:
        pool = rng.choice(train_world, CFG["pool"], replace=False)
        B = float(rng.choice(CFG["train_budgets"]))
        env = DualEnv(X, Y, c, thr, pool, B, CFG["batch"], CFG["init_n"], seed=int(rng.integers(1e9)))
        s, done, acts = env.reset(), False, []
        eps = max(0.05, 1 - ep / (0.5 * episodes))
        while not done:
            a = ag.act(s, eps)
            # counterfactual, cost-aware reward for every strategy (train world only):
            # r_k = hits_k - rho * cpu_k, rho = current hits per CPU-second (opportunity cost)
            rho = env.hit_rate()
            hc = [env.batch_hits(k, with_cost=True) for k in range(N_ACTIONS)]
            rvec = [h - rho * cst for h, cst in hc]
            s2, r, done = env.step(a)
            ag.remember(s, a, rvec, s2, done)
            for _ in range(2):
                ag.learn(beta=0.4 + 0.6 * ep / episodes)
            s = s2; acts.append(a)
        loss = float(np.mean(ag.losses[-50:])) if ag.losses else None
        log.append(dict(ep=ep, budget=B, recall=env.hits / max(env.n_top, 1), loss=loss,
                        actions=np.bincount(acts, minlength=N_ACTIONS).tolist()))
        bar.set_postfix(recall=f"{env.hits/max(env.n_top,1):.3f}")
        if verbose and (ep % 25 == 0 or ep == episodes - 1):
            tqdm.write(f"[{variant}] episode {ep+1}/{episodes} budget={B:.0f}s recall={log[-1]['recall']:.3f} "
                       f"loss={loss} elapsed={time.time()-t0:.0f}s")
    ag.save(f"{OUT}agent_{variant}.pt")
    json.dump(log, open(f"{OUT}trainlog_{variant}.json", "w"))
    return ag
