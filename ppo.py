"""PPO in plain NumPy. Candidates = best packet of each class, plus WAIT.
One small network scores every candidate, with a mask for empty classes."""
import numpy as np
from schedulers import utility, can_make_it, Base

N_ACT, N_FEAT = 5, 16


def adam(params, grads, state, lr):
    state["t"] += 1
    for k in params:
        state["m"][k] = 0.9 * state["m"][k] + 0.1 * grads[k]
        state["v"][k] = 0.999 * state["v"][k] + 0.001 * grads[k] ** 2
        m = state["m"][k] / (1 - 0.9 ** state["t"])
        v = state["v"][k] / (1 - 0.999 ** state["t"])
        params[k] -= lr * m / (np.sqrt(v) + 1e-8)


class Net:
    def __init__(self, n_in, hidden, rng):
        self.p = {"W1": rng.normal(0, 1 / np.sqrt(n_in), (n_in, hidden)), "b1": np.zeros(hidden),
                  "W2": rng.normal(0, 0.05, hidden), "b2": np.zeros(1)}
        self.opt = {"t": 0, "m": {k: 0 * v for k, v in self.p.items()},
                    "v": {k: 0 * v for k, v in self.p.items()}}

    def forward(self, x):
        h = np.tanh(x @ self.p["W1"] + self.p["b1"])
        return h @ self.p["W2"] + self.p["b2"][0], h

    def step(self, x, h, dout, lr):
        dh = dout[..., None] * self.p["W2"] * (1 - h ** 2)
        x2, h2 = x.reshape(-1, x.shape[-1]), h.reshape(-1, h.shape[-1])
        g = {"W1": x2.T @ dh.reshape(-1, h.shape[-1]), "b1": dh.reshape(-1, h.shape[-1]).sum(0),
             "W2": h2.T @ dout.ravel(), "b2": np.array([dout.sum()])}
        adam(self.p, g, self.opt, lr)


class PPOScheduler(Base):
    def __init__(self, seed=0, drop=()):
        self.rng = np.random.default_rng(seed)
        self.actor = Net(N_FEAT, 32, self.rng)
        self.critic = Net(N_FEAT * N_ACT, 32, self.rng)
        self.drop = set(drop)          # ablations: "prediction", "buffer", "deadline"
        self.training = False
        self.buf, self.pending = [], 0.0

    def observe(self, q, c):
        best = [None] * 4
        score = [-1e9] * 4
        for p in q:
            u = utility(p, c) - (0 if can_make_it(p, c) else 5)
            if u > score[p.cls]:
                best[p.cls], score[p.cls] = p, u
        prob = 0.5 if "prediction" in self.drop else c["prob"]
        occ = 0.0 if "buffer" in self.drop else c["occupancy"]
        g = [prob, occ, min(c["to_end"] / 35, 1), c["cap"] / max(c["full"], 1e-9)]
        x = np.zeros((N_ACT, N_FEAT))
        mask = np.zeros(N_ACT, bool)
        for i, p in enumerate(best):
            if p is None:
                continue
            slack = (p.deadline - c["t"] - c["delay_steps"]) / 720
            if "deadline" in self.drop:
                slack, u = 0.0, p.value / 10 - 0.3 * min(p.left / 80, 1)
            else:
                u = utility(p, c)
            fits = float(p.left <= c["cap"])
            size = min(p.left / 80, 1)
            x[i] = [u, p.value / 10, size, np.clip(slack, -1, 1), fits, 1 - p.left / p.size, 0,
                    *g, prob * size, (1 - prob) * fits, occ * size, u * u, 1]
            mask[i] = True
        x[4] = [0, 0, 0, 0, 0, 0, 1, *g, 0, 0, 0, 0, 1]      # WAIT
        mask[4] = True
        return best, x, mask

    def probs(self, x, mask):
        logits, h = self.actor.forward(x)
        logits = np.where(mask, logits + np.where(np.arange(N_ACT) == 4, -3.0, 0.0), -1e9)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True), h

    def select(self, q, c):
        best, x, mask = self.observe(q, c)
        pr, _ = self.probs(x, mask)
        if not self.training:
            a = int(pr.argmax())
        else:
            a = int(self.rng.choice(N_ACT, p=pr))
            value = self.critic.forward(x.ravel())[0]
            self.buf.append([x, mask, a, np.log(pr[a]), value, 0.0])
        return None if a == 4 else best[a]

    def feedback(self, reward):
        if self.training and self.buf:
            self.buf[-1][5] += (reward + self.pending) / 10
            self.pending = 0.0
        elif self.training:
            self.pending += reward

    def update(self, lr=3e-3, gamma=0.995, lam=0.95, clip=0.2, epochs=4, batch=256):
        x, mask, a, logp, v, r = (np.array(col) for col in zip(*self.buf))
        adv, last = np.zeros(len(r)), 0.0
        for t in reversed(range(len(r))):
            nxt = v[t + 1] if t + 1 < len(r) else 0.0
            last = r[t] + gamma * nxt - v[t] + gamma * lam * last
            adv[t] = last
        ret = adv + v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(epochs):
            idx = self.rng.permutation(len(r))
            for s in range(0, len(r), batch):
                i = idx[s:s + batch]
                pr, h = self.probs(x[i], mask[i])
                chosen = pr[np.arange(len(i)), a[i]]
                ratio = np.exp(np.log(chosen + 1e-12) - logp[i])
                active = ~(((ratio > 1 + clip) & (adv[i] > 0)) | ((ratio < 1 - clip) & (adv[i] < 0)))
                onehot = np.eye(N_ACT)[a[i]]
                dlogit = -(active * ratio * adv[i])[:, None] * (onehot - pr)
                logs = np.where(mask[i], np.log(pr + 1e-12), 0)
                ent = -(pr * logs).sum(1, keepdims=True)
                dlogit += 0.01 * pr * (logs + ent)           # entropy bonus
                self.actor.step(x[i], h, dlogit / len(i), lr)
                xc = x[i].reshape(len(i), -1)
                pred, hc = self.critic.forward(xc)
                self.critic.step(xc, hc, (pred - ret[i]) / len(i), lr)
        self.buf = []
