"""Train an RL agent on the TRAIN world only (MOFs never used in evaluation).

usage: python train.py <variant> [episodes]
variants: d3qn_per (proposed), d3qn (no PER), dqn (vanilla: no double, no dueling, no PER)
"""
import sys, json, time
import numpy as np
from casa.env import load_data, split_worlds, DiscoveryEnv, N_ACTIONS
from casa.agent import D3QNAgent

CFG = dict(budget_s=1200.0, batch=10, init_n=30, pool=16000, top_frac=0.01)
VARIANTS = {"d3qn_per": dict(double=True, dueling=True, per=True),
            "d3qn": dict(double=True, dueling=True, per=False),
            "dqn": dict(double=False, dueling=False, per=False)}


def main(variant, episodes=400, seed=0):
    X, y, c, _ = load_data("data/h2_structure_descriptors.csv")
    train_world, _ = split_worlds(len(y))
    agent = D3QNAgent(DiscoveryEnv.STATE_DIM, N_ACTIONS, seed=seed, **VARIANTS[variant])
    rng = np.random.default_rng(1000 + seed)
    log, t0 = [], time.time()
    from tqdm import tqdm
    bar = tqdm(range(episodes), desc=variant, ncols=100, mininterval=1.0)
    for ep in bar:
        pool = rng.choice(train_world, CFG["pool"], replace=False)
        env = DiscoveryEnv(X, y, c, pool, CFG["budget_s"], CFG["batch"], CFG["init_n"],
                           seed=int(rng.integers(1e9)), top_frac=CFG["top_frac"])
        s, done, ep_ret = env.reset(), False, 0.0
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))
        beta = 0.4 + 0.6 * ep / episodes
        acts = []
        while not done:
            a = agent.act(s, eps)
            s2, r, done = env.step(a)
            agent.buf.add(s, a, r, s2, float(done))
            for _ in range(4):
                agent.learn(beta=beta)
            s, ep_ret = s2, ep_ret + r
            acts.append(a)
        loss = float(np.mean(agent.losses[-50:])) if agent.losses else None
        log.append(dict(ep=ep, reward=ep_ret, recall=env.hits / env.n_top, eps=eps, loss=loss,
                        actions=np.bincount(acts, minlength=N_ACTIONS).tolist()))
        bar.set_postfix(recall=f"{env.hits/env.n_top:.3f}", eps=f"{eps:.2f}")
        if ep % 25 == 0 or ep == episodes - 1:
            tqdm.write(f"[{variant}] episode {ep+1}/{episodes}  recall={env.hits/env.n_top:.3f}  "
                       f"eps={eps:.2f}  loss={loss}  elapsed={time.time()-t0:.0f}s")
    agent.save(f"results/agent_{variant}.pt")
    json.dump(log, open(f"results/trainlog_{variant}.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 400)
