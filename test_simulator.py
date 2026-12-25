"""Run: python test_simulator.py"""
from simulator import Simulator, config, make_trace
from schedulers import FIFO, GreedyUtility

cfg = config("nominal")
a, b = make_trace(cfg, 1), make_trace(cfg, 1)
assert (a["rate"] == b["rate"]).all(), "trace must be reproducible"
assert (a["rate"][~a["visible"]] == 0).all(), "no data outside contacts"
sim = Simulator(cfg, 1)
first = sim.run(GreedyUtility())
assert first == sim.run(GreedyUtility()), "a run must not modify the trace"
for s in (FIFO(), GreedyUtility()):
    r = sim.run(s)
    assert 0 <= r["delivery_ratio"] <= 1 and 0 <= r["utilisation"] <= 1 + 1e-9
print("all tests passed")
