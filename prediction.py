"""Predict whether the link is usable HORIZON steps ahead (causal features only)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score, brier_score_loss)
from simulator import make_trace, config, SCENARIOS

HORIZON = 5


def features(tr, cfg):
    up = (tr["rate"] > 0).astype(float)
    n = len(up)
    cols = [up, tr["rate"], tr["phase"] / cfg["contact_every"],
            (tr["phase"] + HORIZON) % cfg["contact_every"] < cfg["contact_len"]]  # from the pass schedule
    cols += [np.r_[np.zeros(k), up[:-k]] for k in (1, 2, 3)]
    for w in (5, 15):
        c = np.cumsum(np.r_[0, up])
        i = np.arange(n)
        cols.append((c[i + 1] - c[np.maximum(i + 1 - w, 0)]) / w)
    return np.column_stack(cols).astype(float)


def dataset(seeds):
    X, y = [], []
    for seed in seeds:
        for name in SCENARIOS:
            cfg = config(name)
            tr = make_trace(cfg, seed)
            X.append(features(tr, cfg)[:-HORIZON])
            y.append((tr["rate"] > 0)[HORIZON:])
    return np.vstack(X), np.concatenate(y)


class LinkPredictor:
    def __init__(self, model):
        self.model = model

    def predict_trace(self, tr, cfg):
        return self.model.predict_proba(features(tr, cfg))[:, 1]


def train_and_evaluate():
    X, y = dataset(range(100, 130))          # train
    Xv, yv = dataset(range(200, 208))        # validation: picks the model
    Xt, yt = dataset(range(300, 310))        # test: reported only
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=4, random_state=0),
        "MLP neural net": make_pipeline(StandardScaler(), MLPClassifier((32, 16), max_iter=60, random_state=0)),
    }
    rows, val = [], {}
    for name, m in models.items():
        m.fit(X, y)
        val[name] = average_precision_score(yv, m.predict_proba(Xv)[:, 1])
        pr = m.predict_proba(Xt)[:, 1]
        hat = pr >= 0.5
        rows.append(dict(model=name, precision=precision_score(yt, hat), recall=recall_score(yt, hat),
                         f1=f1_score(yt, hat), pr_auc=average_precision_score(yt, pr),
                         brier=brier_score_loss(yt, pr), val_pr_auc=val[name]))
    best = max(val, key=val.get)
    return LinkPredictor(models[best]), best, rows, float(yt.mean())
