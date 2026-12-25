"""Baseline schedulers. select() returns a Packet, or None to wait."""
import numpy as np


def utility(p, c):
    """Interpretable score: value, deadline urgency, age, minus size penalty."""
    slack = max(p.deadline - c["t"] - c["delay_steps"], 0)
    urgency = 1 / (1 + slack / 120)
    age = min((c["t"] - p.created) / 720, 1)
    return p.value / 10 + urgency + 0.2 * age - 0.3 * min(p.left / 80, 1)


def can_make_it(p, c):
    return p.deadline >= c["t"] + c["delay_steps"]


class Base:
    def feedback(self, reward):
        pass


class FIFO(Base):
    def select(self, q, c):
        return min(q, key=lambda p: p.created)


class StaticPriority(Base):
    def select(self, q, c):
        return max(q, key=lambda p: (p.value, -p.created))


class GreedyUtility(Base):
    def select(self, q, c):
        ok = [p for p in q if can_make_it(p, c)]
        return max(ok or q, key=lambda p: utility(p, c))


class PredictionOnly(GreedyUtility):
    """If the link is likely to drop, prefer packets that finish in this step."""
    def select(self, q, c):
        if c["prob"] < 0.5:
            small = [p for p in q if p.left <= c["cap"] and can_make_it(p, c)]
            if small:
                return max(small, key=lambda p: utility(p, c))
        return super().select(q, c)
