"""Train the predictor and PPO, then compare all schedulers on unseen seeds.
Usage: python run_experiments.py [--episodes 150]"""
import argparse, time
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulator import Simulator, config, SCENARIOS
from prediction import train_and_evaluate
from schedulers import FIFO, StaticPriority, GreedyUtility, PredictionOnly
from ppo import PPOScheduler

TEST_SEEDS = range(5000, 5020)


def train_ppo(predictor, episodes, seed, drop=()):
    agent = PPOScheduler(seed, drop)
    agent.training = True
    names = list(SCENARIOS)
    curve = []
    for ep in range(episodes):
        sim = Simulator(config(names[ep % len(names)]), 10_000 + seed * 1000 + ep)
        curve.append(sim.run(agent, predictor)["weighted_on_time"])
        if ep % 2 == 1:
            agent.update(lr=3e-3 * (1 - 0.8 * ep / episodes))
    agent.training = False
    return agent, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=150)
    n = ap.parse_args().episodes
    t0 = time.time()

    predictor, best, rows, positive = train_and_evaluate()
    pd.DataFrame(rows).to_csv("results/link_models.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("selected:", best, "| share of usable-link steps in test:", round(positive, 3))

    agents = {"ASTRA-COMM": [train_ppo(predictor, n, s) for s in range(3)],
              "No prediction": [train_ppo(predictor, n, s, ("prediction",)) for s in range(3)],
              "No buffer state": [train_ppo(predictor, n, s, ("buffer",)) for s in range(3)],
              "No deadline feature": [train_ppo(predictor, n, s, ("deadline",)) for s in range(3)]}
    methods = {"FIFO": [FIFO()], "Static priority": [StaticPriority()],
               "Greedy utility": [GreedyUtility()], "Prediction-only": [PredictionOnly()],
               **{k: [a for a, _ in v] for k, v in agents.items()}}

    out = []
    for scen in SCENARIOS:
        for seed in TEST_SEEDS:
            sim = Simulator(config(scen), seed)
            for name, policies in methods.items():
                res = pd.DataFrame([sim.run(p, predictor) for p in policies]).mean()
                out.append({"scenario": scen, "seed": seed, "method": name, **res})
    df = pd.DataFrame(out)
    df.to_csv("results/episodes.csv", index=False)

    per_seed = df.groupby(["method", "seed"], sort=False).mean(numeric_only=True)
    summary = per_seed.groupby("method", sort=False).mean()
    summary["ci95_weighted"] = 1.96 * per_seed.groupby("method", sort=False)["weighted_on_time"].std() / np.sqrt(len(TEST_SEEDS))
    summary.to_csv("results/summary.csv")
    df.pivot_table("weighted_on_time", "method", "scenario", sort=False).to_csv("results/by_scenario.csv")

    # paired differences against ASTRA-COMM on identical traces
    w = per_seed["weighted_on_time"].unstack("method")
    diff = w[["ASTRA-COMM"]].values - w.drop(columns="ASTRA-COMM")
    pd.DataFrame({"mean_diff": diff.mean(), "ci95": 1.96 * diff.std() / np.sqrt(len(diff))}).to_csv("results/paired.csv")

    main_methods = summary.loc[["FIFO", "Static priority", "Greedy utility", "Prediction-only", "ASTRA-COMM"]]
    for col, label, fn in [("delivery_ratio", "Delivery ratio", "delivery_ratio.png"),
                           ("weighted_on_time", "Value-weighted on-time delivery", "weighted_on_time.png")]:
        plt.figure(figsize=(7, 4))
        plt.bar(main_methods.index, main_methods[col])
        plt.ylabel(label); plt.xticks(rotation=15); plt.tight_layout()
        plt.savefig("results/" + fn, dpi=180); plt.close()
    plt.figure(figsize=(7, 4))
    m = pd.DataFrame(rows).set_index("model")[["precision", "recall", "f1", "pr_auc"]]
    m.T.plot.bar(ax=plt.gca(), rot=0); plt.ylim(0, 1.05); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig("results/link_models.png", dpi=180); plt.close()
    plt.figure(figsize=(7, 4))
    for _, curve in agents["ASTRA-COMM"]:
        plt.plot(pd.Series(curve).rolling(15, min_periods=1).mean())
    plt.xlabel("Training episode"); plt.ylabel("Weighted on-time delivery"); plt.tight_layout()
    plt.savefig("results/training_curve.png", dpi=180); plt.close()

    print(summary.round(3).to_string())
    print(pd.read_csv("results/paired.csv").round(4).to_string(index=False))
    print(pd.read_csv("results/by_scenario.csv").round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
