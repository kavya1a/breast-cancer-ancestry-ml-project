"""95% bootstrap interval for the European minus African gap in balanced accuracy.

Uses the out-of-fold subtype predictions from models.py (every patient predicted once, by the
fold_subtype folds). Patients are resampled within each ancestry group, 2,000 times.
Run: python modeling/gap_bootstrap.py <data folder>
"""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as bas, accuracy_score as acc

warnings.filterwarnings("ignore")
D = sys.argv[1]
d = pd.read_csv(f"{D}/results/predictions/subtype_predictions.csv")
rng = np.random.default_rng(42)
out = {}
for (m, s), g in d[d.split == "oof"].groupby(["model", "setting"]):
    E, A = g[g.ancestry == "European"], g[g.ancestry == "African"]
    diffs = []
    for _ in range(2000):
        e = E.sample(len(E), replace=True, random_state=rng.integers(1e9))
        a = A.sample(len(A), replace=True, random_state=rng.integers(1e9))
        diffs.append(bas(e.true, e.pred) - bas(a.true, a.pred))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out[f"{m}|{s}"] = {"gap_balanced_acc": round(bas(E.true, E.pred) - bas(A.true, A.pred), 3),
                       "ci95": [round(lo, 3), round(hi, 3)],
                       "gap_accuracy": round(acc(E.true, E.pred) - acc(A.true, A.pred), 3)}
    print(f"{m:7s} {s:26s} gap {out[f'{m}|{s}']['gap_balanced_acc']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
json.dump(out, open(f"{D}/results/gap_bootstrap.json", "w"), indent=1)
