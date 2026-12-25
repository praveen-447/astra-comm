"""Spacecraft-to-Earth link and buffer simulator (1 step = 60 s)."""
from dataclasses import dataclass
import numpy as np

STEP_S = 60
CLASSES = ["science", "engineering", "navigation", "urgent"]
VALUE = [3.0, 4.0, 6.0, 10.0]                        # mission value of each class
SIZE_MB = [(20, 80), (2, 10), (1, 4), (0.5, 2)]
DEADLINE_H = [(8, 20), (5, 12), (3, 7), (1.5, 4)]
MIX = [0.45, 0.30, 0.15, 0.10]

BASE = dict(steps=1440, contact_every=180, contact_len=35, rate_mbps=2.0,
            p_fail=0.06, p_recover=0.25, buffer_mb=1200, arrivals_per_h=14,
            deadline_scale=1.0, delay_s=600)
SCENARIOS = {
    "nominal": {},
    "sparse_contact": dict(contact_every=300, contact_len=30),
    "high_outage": dict(p_fail=0.18, p_recover=0.18),
    "low_buffer": dict(buffer_mb=400),
    "deadline_heavy": dict(deadline_scale=0.55),
}


@dataclass
class Packet:
    cls: int
    size: float
    created: int
    deadline: int
    left: float

    @property
    def value(self):
        return VALUE[self.cls]


def config(name):
    return {**BASE, **SCENARIOS[name]}


def make_trace(cfg, seed):
    """Link and packet arrivals depend only on (cfg, seed), so every scheduler
    is compared on identical conditions."""
    rng = np.random.default_rng(seed)
    n = cfg["steps"]
    offset = int(rng.integers(0, cfg["contact_every"]))
    phase = (np.arange(n) + offset) % cfg["contact_every"]
    visible = phase < cfg["contact_len"]
    good = np.ones(n, bool)
    for t in range(1, n):                            # two-state Markov outages
        good[t] = (rng.random() > cfg["p_fail"]) if good[t - 1] else (rng.random() < cfg["p_recover"])
    rate = cfg["rate_mbps"] * np.clip(rng.normal(1, 0.15, n), 0.5, 1.5)
    rate = np.where(visible & good, rate, 0.0)
    arrivals = []
    for t in range(n):
        batch = []
        for _ in range(rng.poisson(cfg["arrivals_per_h"] * STEP_S / 3600)):
            c = int(rng.choice(4, p=MIX))
            size = float(rng.uniform(*SIZE_MB[c]))
            life = rng.uniform(*DEADLINE_H[c]) * 3600 / STEP_S * cfg["deadline_scale"]
            batch.append(Packet(c, size, t, t + int(life), size))
        arrivals.append(batch)
    return dict(visible=visible, rate=rate, phase=phase, arrivals=arrivals)


class Simulator:
    def __init__(self, cfg, seed):
        self.cfg, self.trace = cfg, make_trace(cfg, seed)

    def run(self, scheduler, predictor=None):
        cfg, tr = self.cfg, self.trace
        queue, used = [], 0.0
        s = dict(generated=0, delivered=0, on_time=0, on_time_mb=0.0, delay=0.0,
                 overflow=0, value_total=0.0, value_on_time=0.0, sent_mb=0.0,
                 capacity_mb=0.0, tx_s=0.0)
        probs = predictor.predict_trace(tr, cfg) if predictor else np.full(cfg["steps"], 0.5)
        for t in range(cfg["steps"]):
            reward = 0.0
            for p in [p for p in queue if p.deadline <= t]:      # expire
                queue.remove(p)
                used -= p.size
                reward -= 0.3 * p.value
            for src in tr["arrivals"][t]:
                p = Packet(**vars(src))                          # private copy
                s["generated"] += 1
                s["value_total"] += p.value
                if used + p.size > cfg["buffer_mb"]:
                    s["overflow"] += 1
                    reward -= 0.5 * p.value
                else:
                    queue.append(p)
                    used += p.size
            rate = tr["rate"][t]
            cap = full = rate * STEP_S / 8                       # MB this step
            s["capacity_mb"] += full
            while cap > 1e-9 and queue:
                ctx = dict(t=t, cap=cap, full=full, rate=rate, prob=probs[t],
                           to_end=max(cfg["contact_len"] - tr["phase"][t], 0),
                           occupancy=used / cfg["buffer_mb"], delay_steps=cfg["delay_s"] / STEP_S)
                p = scheduler.select(queue, ctx)
                if p is None:                                    # WAIT
                    break
                sent = min(cap, p.left)                          # fragments are kept
                p.left -= sent
                cap -= sent
                s["sent_mb"] += sent
                s["tx_s"] += STEP_S * sent / full
                if p.left <= 1e-9:
                    queue.remove(p)
                    used -= p.size
                    arrive = t + ctx["delay_steps"]
                    s["delivered"] += 1
                    s["delay"] += (arrive - p.created) * STEP_S / 60
                    if arrive <= p.deadline:
                        s["on_time"] += 1
                        s["on_time_mb"] += p.size
                        s["value_on_time"] += p.value
                        reward += p.value
                    else:
                        reward += 0.1 * p.value
            scheduler.feedback(reward)
        g, d = max(s["generated"], 1), max(s["delivered"], 1)
        return {
            "weighted_on_time": s["value_on_time"] / max(s["value_total"], 1e-9),
            "delivery_ratio": s["delivered"] / g,
            # packets still in flight or queued at the end count as not on time
            "deadline_miss": 1 - s["on_time"] / g,
            "mean_delay_min": s["delay"] / d,
            "overflow_pkts": s["overflow"],
            "useful_mb_per_h": s["on_time_mb"] / (cfg["steps"] * STEP_S / 3600),
            "utilisation": s["sent_mb"] / max(s["capacity_mb"], 1e-9),
            "energy_j_per_mb": 20.0 * s["tx_s"] / max(s["sent_mb"], 1e-9),  # 20 W assumed
        }
