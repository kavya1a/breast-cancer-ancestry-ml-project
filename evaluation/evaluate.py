"""Subgroup evaluation of the subtype predictions (Karma's contribution as the evaluation part of the team plan).

Reads predictions/subtype_predictions.csv and compares two groups:
  --group ancestry  (main)    European vs African genetic ancestry
  --group race      (backup)  self-reported White vs Black
"""

import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["LumA", "LumB", "Basal", "Her2", "Normal"]
CODE = {c: i for i, c in enumerate(CLASSES)}
K, BAS = len(CLASSES), CODE["Basal"]
HEADLINE = ("logreg", "with_pam50")
BASELINE, REWEIGHTED = "without_pam50", "reweighted_without_pam50"
COLORS = ["#4C72B0", "#DD8452"]
SMALL = 10  # cells with fewer patients than this are flagged as unreliable


# ---------- metrics (all computed from a 5x5 confusion matrix) ----------
def cm_of(t, p):
    return np.bincount(t * K + p, minlength=K * K).reshape(K, K)


def metrics_cm(cm):
    """accuracy, balanced accuracy (mean recall over subtypes present), macro-F1, Basal sensitivity."""
    sup, pred, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    seen = sup > 0
    f1 = np.where(sup + pred > 0, 2 * tp / np.maximum(sup + pred, 1), 0).mean()
    bs = tp[BAS] / sup[BAS] if sup[BAS] else np.nan
    return tp.sum() / cm.sum(), (tp[seen] / sup[seen]).mean(), f1, bs


def codes(x):
    return x.true.map(CODE).to_numpy(), x.pred.map(CODE).to_numpy()


def ece(x, bins=10):
    P = x[[f"prob_{c}" for c in CLASSES]].to_numpy()
    conf, hit = P.max(1), (np.array(CLASSES)[P.argmax(1)] == x.true.to_numpy()).astype(float)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return e


def assign_group(df, col):
    """Adds a 'group' column and keeps only the two comparison groups. Returns (df, (reference, comparison))."""
    print(f"Raw '{col}' values:\n{df.drop_duplicates('patient_id')[col].value_counts(dropna=False)}\n")
    if col == "ancestry":
        G = ("European", "African")
        df = df.assign(group=df.ancestry)
    else:
        def r(v):
            v = str(v).lower()
            return "White" if "white" in v else "Black" if "black" in v else np.nan
        G = ("White", "Black")
        df = df.assign(group=df.race.map(r))
    return df[df.group.isin(G)].copy(), G


# ---------- scorecard: per model x setting x group, with bootstrap CIs ----------
def scorecard(d, B):
    rows = []
    for (m, s, g), x in d.groupby(["model", "setting", "group"]):
        t, p = codes(x)
        pt = np.array(metrics_cm(cm_of(t, p)))
        rng = np.random.default_rng(42)          # same seed per group, so results are reproducible
        boots = np.array([metrics_cm(cm_of(t[i], p[i]))
                          for i in (rng.integers(0, len(t), len(t)) for _ in range(B))])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        n_by = x.true.value_counts().reindex(CLASSES, fill_value=0)
        row = dict(model=m, setting=s, group=g, n=x.patient_id.nunique(), n_basal=int(n_by["Basal"]),
                   acc=pt[0], bacc=pt[1], f1=pt[2], basal_sens=pt[3], basal_fnr=1 - pt[3], ece=ece(x))
        for j, k in enumerate(["acc", "bacc", "f1", "basal_sens"]):
            row[f"{k}_lo"], row[f"{k}_hi"] = lo[j], hi[j]
        row.update({f"n_{c}": int(n_by[c]) for c in CLASSES})
        row["small_subtypes"] = ";".join(c for c in CLASSES if n_by[c] < SMALL)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- paired bootstrap of the gap, robustness and re-weighting verdict ----------
def gap_bootstrap(oof, G, B):
    ref, cmp_ = G
    rows, verdicts = [], []
    ci = lambda v: np.nanpercentile(v, [2.5, 97.5])
    for model, dm in oof.groupby("model"):
        settings = sorted(dm.setting.unique())
        ids = {g: np.sort(dm[dm.group == g].patient_id.unique()) for g in G}
        arr = {}
        for s in settings:
            d = dm[dm.setting == s].drop_duplicates("patient_id").set_index("patient_id")
            for g in G:
                arr[s, g] = codes(d.loc[ids[g]])          # same patient order in every setting

        def stats(idx):
            out = {}
            for s in settings:
                cms, r = {}, {}
                for g in G:
                    t, p = arr[s, g]
                    cms[g] = cm_of(t[idx[g]], p[idx[g]])
                    _, r[f"bacc_{g}"], _, r[f"bs_{g}"] = metrics_cm(cms[g])
                r["gap"] = r[f"bacc_{ref}"] - r[f"bacc_{cmp_}"]
                r["gap_basal_sens"] = r[f"bs_{ref}"] - r[f"bs_{cmp_}"]
                r["pooled"] = metrics_cm(cms[ref] + cms[cmp_])[1]
                out[s] = r
            return out

        point = stats({g: np.arange(len(ids[g])) for g in G})
        rng = np.random.default_rng(42)
        boots = [stats({g: rng.integers(0, len(ids[g]), len(ids[g])) for g in G}) for _ in range(B)]
        for s in settings:
            r = dict(model=model, setting=s, n_ref=len(ids[ref]), n_cmp=len(ids[cmp_]), **point[s])
            for k in ["gap", "gap_basal_sens", "pooled"]:
                r[f"{k}_lo"], r[f"{k}_hi"] = ci([b[s][k] for b in boots])
            r["gap_ci_excludes_0"] = not (r["gap_lo"] <= 0 <= r["gap_hi"])
            rows.append(r)
        if {BASELINE, REWEIGHTED} <= set(settings):
            dg = [b[REWEIGHTED]["gap"] - b[BASELINE]["gap"] for b in boots]
            dp = [b[REWEIGHTED]["pooled"] - b[BASELINE]["pooled"] for b in boots]
            gl, gh = ci(dg); pl, ph = ci(dp)
            d_overall = point[REWEIGHTED]["pooled"] - point[BASELINE]["pooled"]
            verdicts.append(dict(model=model, d_gap=point[REWEIGHTED]["gap"] - point[BASELINE]["gap"],
                                 d_gap_lo=gl, d_gap_hi=gh, d_overall=d_overall, d_overall_lo=pl, d_overall_hi=ph,
                                 meets_rule=bool((gh < 0 or gl > 0) and d_overall > -0.02)))
    return pd.DataFrame(rows), pd.DataFrame(verdicts)


# ---------- test-set results, includes the 76 vs 76 settings ----------
def test_table(d, B):
    rows = []
    for (m, s, g), x in d.groupby(["model", "setting", "group"]):
        t, p = codes(x)
        acc, bacc, _, bs = metrics_cm(cm_of(t, p))
        rng = np.random.default_rng(42)
        bb = [metrics_cm(cm_of(t[i], p[i]))[1] for i in (rng.integers(0, len(t), len(t)) for _ in range(B))]
        rows.append(dict(model=m, setting=s, group=g, n=len(x), n_basal=int((t == BAS).sum()), acc=acc,
                         bacc=bacc, bacc_lo=np.percentile(bb, 2.5), bacc_hi=np.percentile(bb, 97.5), basal_sens=bs))
    return pd.DataFrame(rows)


# ---------- figures ----------
def fig_bars(sc, G, tag, out):
    s = sc[(sc.model == HEADLINE[0]) & (sc.setting == HEADLINE[1])].set_index("group")
    keys = ["acc", "bacc", "f1"]
    fig, ax = plt.subplots(figsize=(7, 4.5)); w = 0.35
    for i, (g, col) in enumerate(zip(G, COLORS)):
        err = [[s.loc[g, k] - s.loc[g, f"{k}_lo"] for k in keys], [s.loc[g, f"{k}_hi"] - s.loc[g, k] for k in keys]]
        ax.bar(np.arange(3) + (i - .5) * w, [s.loc[g, k] for k in keys], w, yerr=err, capsize=3,
               color=col, label=f"{g} (n={int(s.loc[g, 'n'])})")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Accuracy", "Balanced accuracy", "Macro F1"])
    ax.set_ylim(0, 1.15); ax.set_ylabel("Score"); ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.set_title(f"{HEADLINE[0]}, {HEADLINE[1]}: out-of-fold, 95% bootstrap CI")
    plt.tight_layout(); plt.savefig(f"{out}/fig1_performance_{tag}.png", dpi=300); plt.close()


def fig_confusion(oof, G, tag, out):
    d = oof[(oof.model == HEADLINE[0]) & (oof.setting == HEADLINE[1])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, g in zip(axes, G):
        x = d[d.group == g]; cm = cm_of(*codes(x)); norm = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > .5 else "black")
        labels = [f"{c}*" if cm[i].sum() < SMALL else c for i, c in enumerate(CLASSES)]  # * = fewer than 10 true cases
        ax.set_xticks(range(K)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(K)); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{g} (n={x.patient_id.nunique()})")
    fig.text(0.5, 0.01, f"* fewer than {SMALL} patients of this true subtype; rows normalised", ha="center", fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(f"{out}/fig2_confusion_{tag}.png", dpi=300); plt.close()


def fig_forest(gap, G, tag, out):
    r = gap.assign(label=gap.model + " / " + gap.setting).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.errorbar(r.gap, range(len(r)), xerr=[r.gap - r.gap_lo, r.gap_hi - r.gap], fmt="o", color="k", capsize=3)
    ax.axvline(0, ls="--", color="gray"); ax.set_yticks(range(len(r))); ax.set_yticklabels(r.label)
    ax.set_xlabel(f"{G[0]} minus {G[1]} balanced accuracy (95% paired bootstrap CI)")
    plt.tight_layout(); plt.savefig(f"{out}/fig3_gap_forest_{tag}.png", dpi=300); plt.close()


def fig_calibration(oof, G, tag, out):
    d = oof[(oof.model == HEADLINE[0]) & (oof.setting == HEADLINE[1])]
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], "k--", lw=1)
    for g, col in zip(G, COLORS):
        x = d[d.group == g]; P = x[[f"prob_{c}" for c in CLASSES]].to_numpy()
        conf = P.max(1); hit = (np.array(CLASSES)[P.argmax(1)] == x.true.to_numpy()).astype(float)
        t = pd.DataFrame(dict(c=conf, h=hit, b=pd.qcut(conf, 5, duplicates="drop"))).groupby("b", observed=True).mean()
        ax.plot(t.c, t.h, "o-", color=col, label=f"{g} (n={len(x)})")
    ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Observed accuracy"); ax.legend(frameon=False)
    ax.set_title(f"Calibration, {HEADLINE[0]} {HEADLINE[1]} (OOF)")
    plt.tight_layout(); plt.savefig(f"{out}/fig4_calibration_{tag}.png", dpi=300); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions/subtype_predictions.csv")
    ap.add_argument("--group", choices=["ancestry", "race"], default="ancestry")
    ap.add_argument("--out", default="results/evaluation")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tag = a.group

    df, G = assign_group(pd.read_csv(a.pred), a.group)
    oof, test = df[df.split == "oof"], df[df.split == "test"]
    print(f"Groups: reference={G[0]}, comparison={G[1]}")
    print(oof.drop_duplicates("patient_id").group.value_counts(), "\n")

    sc = scorecard(oof, B=1000); sc.to_csv(f"{a.out}/scorecard_{tag}.csv", index=False)
    gap, ver = gap_bootstrap(oof, G, a.boot)
    gap.to_csv(f"{a.out}/gap_robustness_{tag}.csv", index=False); ver.to_csv(f"{a.out}/reweighting_verdict_{tag}.csv", index=False)
    test_table(test, B=1000).to_csv(f"{a.out}/test_set_robustness_{tag}.csv", index=False)

    h = oof[(oof.model == HEADLINE[0]) & (oof.setting == HEADLINE[1]) & (oof.true == "Basal") & (oof.pred != "Basal")]
    pd.crosstab(h.group, h.pred).to_csv(f"{a.out}/missed_basal_{tag}.csv")

    fig_bars(sc, G, tag, a.out); fig_confusion(oof, G, tag, a.out)
    fig_forest(gap, G, tag, a.out); fig_calibration(oof, G, tag, a.out)

    pd.set_option("display.width", 220)
    print("== Gap (reference minus comparison balanced accuracy) ==")
    print(gap[["model", "setting", "n_ref", "n_cmp", f"bacc_{G[0]}", f"bacc_{G[1]}", "gap", "gap_lo", "gap_hi",
               "gap_ci_excludes_0", "pooled"]].round(3).to_string(index=False))
    print("\n== Re-weighting verdict ==\n", ver.round(3).to_string(index=False))
    print(f"\nCells with fewer than {SMALL} patients:\n",
          sc[sc.small_subtypes != ""][["model", "setting", "group", "small_subtypes"]].drop_duplicates(["group", "small_subtypes"]).to_string(index=False))
    print(f"\nWrote tables and figures to {a.out}/")


if __name__ == "__main__":
    main()
