"""Outside checks on the subtype models: GSE268851 (Black vs White triple-negative tumors) and the
B-CAUSE processing-batch check. Only predicted labels exist for these tumors (no true PAM50 subtype),
so this reports % Basal and model agreement, never accuracy.

Run: python evaluation/outside_checks.py [--pred-dir predictions] [--out results/evaluation]
Reads gse268851_{logreg,rf}.csv (sample, race, pred) and bcause_{logreg,rf}.csv (sample_id, model, batch, pred).
"""
import argparse, os
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

MODELS = ["logreg", "rf"]


def basal_rows(df, dataset, model, by):
    """% Basal overall and by a grouping column, with Wilson CIs and a Fisher test between the groups."""
    b = df.pred == "Basal"
    p = fisher_exact(pd.crosstab(df[by], b))[1] if df[by].nunique() == 2 else float("nan")
    rows = []
    for lab, idx in [("All", df.index)] + [(k, v.index) for k, v in df.groupby(by)]:
        k, n = int(b[idx].sum()), len(idx); lo, hi = proportion_confint(k, n, method="wilson")
        rows.append(dict(dataset=dataset, model=model, group=lab, n=n, n_basal=k, pct_basal=100 * k / n,
                         ci_lo=100 * lo, ci_hi=100 * hi, fisher_p_between_groups=p))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="predictions"); ap.add_argument("--out", default="results/evaluation")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows, subtype_tables = [], []

    # ---- GSE268851 ----
    g = {m: pd.read_csv(f"{a.pred_dir}/gse268851_{m}.csv") for m in MODELS}
    assert not g["logreg"].equals(g["rf"]), "logreg and rf files are identical"
    for m, x in g.items():
        assert x["sample"].is_unique and set(x.race.unique()) == {"Black", "White"}, f"check {m} file"
        rows += basal_rows(x, "GSE268851", m, "race")
        subtype_tables.append(pd.crosstab(x.race, x.pred, normalize="index").mul(100).round(1).assign(dataset="GSE268851", model=m))
    both = pd.concat({m: x.set_index("sample").pred for m, x in g.items()}, axis=1).dropna()
    print(f"GSE268851: n={len(both)}, agreement logreg vs rf = {(both.logreg == both.rf).mean():.3f}")
    print(pd.crosstab(both.logreg, both.rf), "\n")

    # ---- B-CAUSE ----
    bc = pd.concat([pd.read_csv(f"{a.pred_dir}/bcause_{m}.csv").assign(model=m) for m in MODELS], ignore_index=True)
    print(bc.groupby(["model", "batch"]).size().to_string(), "\n")
    for m, x in bc.groupby("model"):
        rows += basal_rows(x.reset_index(drop=True), "B-CAUSE", m, "batch")
        subtype_tables.append(pd.crosstab(x.batch, x.pred, normalize="index").mul(100).round(1).assign(dataset="B-CAUSE", model=m))
    w = bc.pivot(index="sample_id", columns="model", values="pred")
    print(f"B-CAUSE: agreement logreg vs rf = {(w.logreg == w.rf).mean():.3f}")
    print(pd.crosstab(w.logreg, w.rf), "\n")

    out = pd.DataFrame(rows)
    out.to_csv(f"{a.out}/outside_checks_basal.csv", index=False)
    pd.concat(subtype_tables).to_csv(f"{a.out}/outside_checks_subtype_pct.csv")
    print(out.round(3).to_string(index=False))
    print("\nTCGA triple-negative benchmark for comparison: 88% Basal (African ancestry), 82% (European).")


if __name__ == "__main__":
    main()
