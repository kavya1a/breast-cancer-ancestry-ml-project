"""Kavya's part of the ECBME4060 project: the models (team README "BY ROLE → Kavya (Models)").

1. Subtype model: logistic regression (baseline) + random forest, tuned on training patients only.
2. The same without the PAM50 genes.
3. Sample-size test: 76 European vs 76 African training patients.
4. Reweighting fix (Aim 3): give African-ancestry training patients equal total weight.
5. Recurrence: Cox model on progression-free survival, fold_recurrence CV, C-index by ancestry.
6. B-CAUSE check: train on ranked TCGA (train split), predict B-CAUSE, % called Basal.

Everything uses the team's split/folds. Scaling and tuning sit inside a Pipeline, so they are fit
on training rows only. Predictions go to predictions/ in one long format for Karma's grading.
Run: .venv-bio/bin/python -I models.py <project dir>
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, confusion_matrix
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")
D = sys.argv[1]
OUT = os.path.join(D, "tcga_brca_outputs")
RES = os.path.join(D, "results"); os.makedirs(f"{RES}/predictions", exist_ok=True)
SEED = 42
TYPES = ["LumA", "LumB", "Basal", "Her2", "Normal"]
GROUPS = ["European", "African"]

lab = pd.read_csv(f"{OUT}/labels.csv", index_col="patient_id")
X = pd.read_csv(f"{OUT}/expression_top5000.csv.gz", index_col="patient_id").loc[lab.index]
pam = set(pd.read_csv(f"{OUT}/pam50_genes.csv").gene)
X_nopam = X[[g for g in X.columns if g not in pam]]
y = lab.subtype
train, test = lab.set == "train", lab.set == "test"
results = {"n_genes": X.shape[1], "n_genes_no_pam50": X_nopam.shape[1]}
pred_rows = []

def lr():  return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
def rf():  return RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=SEED)

def tune(name, make, grid, Xtr, ytr):
    gs = GridSearchCV(make(), grid, scoring="balanced_accuracy",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
    gs.fit(Xtr, ytr)
    print(f"  tuned {name}: {gs.best_params_}  (inner-CV balanced acc {gs.best_score_:.3f})")
    return gs.best_params_, round(gs.best_score_, 3)

def scores(yt, yp):
    return {"n": int(len(yt)), "accuracy": round(accuracy_score(yt, yp), 3),
            "balanced_accuracy": round(balanced_accuracy_score(yt, yp), 3),
            "recall": {t: round(r, 3) for t, r in zip(TYPES, recall_score(yt, yp, labels=TYPES, average=None, zero_division=0))
                       if (yt == t).any()}}

def by_group(df):
    """df has true/pred/ancestry. Overall + each ancestry group."""
    out = {"all": scores(df.true, df.pred)}
    for g in GROUPS:
        s = df[df.ancestry == g]
        out[g] = scores(s.true, s.pred)
    return out

def within_subtype(df):
    """Aim 2: recall for each subtype, split by ancestry (case-mix check)."""
    return {t: {g: (round(float((s := df[(df.true == t) & (df.ancestry == g)]).pred.eq(t).mean()), 3), int(len(s)))
                for g in GROUPS} for t in TYPES}

def record(model, setting, split, idx, pred, proba, classes):
    d = pd.DataFrame({"patient_id": idx, "model": model, "setting": setting, "split": split,
                      "true": y.loc[idx].values, "pred": pred, "ancestry": lab.loc[idx, "ancestry"].values,
                      "race": lab.loc[idx, "race"].values})
    for i, c in enumerate(classes):
        d[f"prob_{c}"] = proba[:, i].round(4)
    pred_rows.append(d)
    return d

def fit_eval(model_name, make, params, Xm, setting, weights=None, train_mask=train):
    """Train on train_mask, predict the test set; then 5-fold out-of-fold over the whole cohort."""
    out = {}
    m = make().set_params(**params)
    fit_kw = {} if weights is None else {(list(m.named_steps)[-1] + "__sample_weight" if hasattr(m, "named_steps") else "sample_weight"): weights[train_mask].values}
    m.fit(Xm[train_mask], y[train_mask], **fit_kw)
    d = record(model_name, setting, "test", Xm.index[test], m.predict(Xm[test]), m.predict_proba(Xm[test]), m.classes_)
    out["test"] = by_group(d)
    if train_mask is train:   # out-of-fold only for full-training settings
        parts = []
        for k in range(5):
            tr_k, te_k = lab.fold_subtype != k, lab.fold_subtype == k
            mk = make().set_params(**params)
            kw = {} if weights is None else {list(fit_kw)[0]: weights[tr_k].values}
            mk.fit(Xm[tr_k], y[tr_k], **kw)
            parts.append(record(model_name, setting, "oof", Xm.index[te_k], mk.predict(Xm[te_k]), mk.predict_proba(Xm[te_k]), mk.classes_))
        oof = pd.concat(parts)
        out["oof"] = by_group(oof)
        out["oof_within_subtype"] = within_subtype(oof)
        cm = {g: confusion_matrix(oof[oof.ancestry == g].true, oof[oof.ancestry == g].pred, labels=TYPES).tolist() for g in GROUPS}
        out["oof_confusion"] = {"labels": TYPES, **cm}
    return out

# ---- 1-2. Subtype models, with and without PAM50 --------------------------------------
print("Tuning on training patients only")
lr_grid = {"logisticregression__C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]}
rf_grid = {"min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.05]}
tuned = {}
for tag, Xm in [("with_pam50", X), ("without_pam50", X_nopam)]:
    tuned[tag] = {"logreg": tune(f"logreg {tag}", lr, lr_grid, Xm[train], y[train]),
                  "rf": tune(f"rf {tag}", rf, rf_grid, Xm[train], y[train])}
results["tuning"] = tuned

results["subtype"] = {}
for tag, Xm in [("with_pam50", X), ("without_pam50", X_nopam)]:
    for name, make in [("logreg", lr), ("rf", rf)]:
        print(f"Subtype: {name} {tag}")
        results["subtype"][f"{name}|{tag}"] = fit_eval(name, make, tuned[tag][name][0], Xm, tag)

# ---- 3. Sample-size test ---------------------------------------------------------------
print("Sample-size test")
eur76 = lab.index.isin(pd.read_csv(f"{OUT}/eur_downsampled_train_ids.csv").patient_id)
afr_tr = (train & (lab.ancestry == "African")).values
results["sample_size"] = {}
for name, make in [("logreg", lr), ("rf", rf)]:
    p = tuned["without_pam50"][name][0]
    for tr_name, mask in [("European_76", pd.Series(eur76, index=lab.index)), ("African_76", pd.Series(afr_tr, index=lab.index))]:
        results["sample_size"][f"{name}|{tr_name}"] = fit_eval(name, make, p, X_nopam, f"trained_on_{tr_name}", train_mask=mask)

# ---- 4. Reweighting (Aim 3) ------------------------------------------------------------
print("Reweighting")
w = pd.Series(1.0, index=lab.index)
n_tr = lab[train].ancestry.value_counts()
w[lab.ancestry == "African"] = n_tr["European"] / n_tr["African"]   # African total weight = European total weight
results["reweighting"] = {"african_weight": round(float(w[lab.ancestry == "African"].iloc[0]), 2)}
for name, make in [("logreg", lr), ("rf", rf)]:
    results["reweighting"][f"{name}|without_pam50"] = fit_eval(name, make, tuned["without_pam50"][name][0], X_nopam, "reweighted_without_pam50", weights=w)

# ---- 5. Recurrence (Aim 4) -------------------------------------------------------------
print("Recurrence (Cox)")
R = lab[lab.pfs_event.notna() & lab.pfs_months.notna() & (lab.pfs_months > 0)].copy()
stage_num = R.stage.map({"I": 1, "II": 2, "III": 3, "IV": 4})
R["stage_num"] = stage_num.fillna(stage_num.median())
R["age_std"] = (R.age - R.age.mean()) / R.age.std()
N_PC = 10
rec_out = {"n": int(len(R)), "events": int(R.pfs_event.sum()),
           "events_by_ancestry": R.groupby("ancestry").pfs_event.sum().astype(int).to_dict(), "n_pcs": N_PC}
oof = {k: pd.Series(np.nan, index=R.index) for k in ["clinical", "expression", "expression+clinical"]}
for k in range(5):
    tr_k, te_k = R.fold_recurrence != k, R.fold_recurrence == k
    pca = make_pipeline(StandardScaler(), PCA(N_PC, random_state=SEED)).fit(X_nopam.loc[R.index[tr_k]])
    pcs = pd.DataFrame(pca.transform(X_nopam.loc[R.index]), index=R.index, columns=[f"PC{i+1}" for i in range(N_PC)])
    feats = {"clinical": ["age_std", "stage_num"], "expression": list(pcs.columns), "expression+clinical": list(pcs.columns) + ["age_std", "stage_num"]}
    Z = pd.concat([R[["pfs_months", "pfs_event", "age_std", "stage_num"]], pcs], axis=1)
    for name, cols in feats.items():
        cph = CoxPHFitter(penalizer=0.1).fit(Z.loc[tr_k, cols + ["pfs_months", "pfs_event"]], "pfs_months", "pfs_event")
        oof[name][te_k] = cph.predict_partial_hazard(Z.loc[te_k, cols]).values
def cidx(s, mask):
    return round(concordance_index(R.pfs_months[mask], -s[mask], R.pfs_event[mask]), 3)
def boot_c(s, mask, n=1000):
    rng = np.random.default_rng(SEED); ids = np.where(mask)[0]; vals = []
    for _ in range(n):
        b = rng.choice(ids, len(ids));
        if R.pfs_event.iloc[b].sum() < 2: continue
        vals.append(concordance_index(R.pfs_months.iloc[b], -s.iloc[b], R.pfs_event.iloc[b]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]
rec_out["c_index"] = {}
for name, s in oof.items():
    rec_out["c_index"][name] = {"all": cidx(s, np.ones(len(R), bool)),
                                **{g: {"c": cidx(s, (R.ancestry == g).values), "ci95": boot_c(s, (R.ancestry == g).values)} for g in GROUPS}}
    pd.DataFrame({"patient_id": R.index, "model": f"cox_{name}", "risk": s.round(5).values, "pfs_months": R.pfs_months.values,
                  "pfs_event": R.pfs_event.values, "ancestry": R.ancestry.values, "fold": R.fold_recurrence.values}
                 ).to_csv(f"{RES}/predictions/recurrence_cox_{name.replace('+', '_')}.csv", index=False)
results["recurrence"] = rec_out

# ---- 6. B-CAUSE check -------------------------------------------------------------------
print("B-CAUSE check")
TR = pd.read_csv(f"{OUT}/tcga_expression_ranked_common.csv.gz", index_col="patient_id").loc[lab.index]
BC = pd.read_csv(f"{OUT}/bcause_expression_ranked_common.csv.gz", index_col="sample_id")[TR.columns]
batch = pd.read_csv(f"{OUT}/bcause_samples.csv", index_col="sample_id").batch.reindex(BC.index)
tn_test = test & (lab.triple_negative == "Yes")
bc_out = {"n": int(len(BC)), "genes": int(TR.shape[1])}
for name, make, grid in [("logreg", lr, lr_grid), ("rf", rf, rf_grid)]:
    p, _ = tune(f"{name} ranked", make, grid, TR[train], y[train])
    m = make().set_params(**p).fit(TR[train], y[train])
    tcga_pred = pd.Series(m.predict(TR[test]), index=TR.index[test])
    bpred = pd.Series(m.predict(BC), index=BC.index)
    bc_out[name] = {"params": p,
                    "tcga_test": by_group(pd.DataFrame({"true": y[test], "pred": tcga_pred, "ancestry": lab.ancestry[test]})),
                    "tcga_test_triple_negative_pct_basal": {g: [round(100 * float((tcga_pred[tn_test & (lab.ancestry == g)] == "Basal").mean()), 1),
                                                                int((tn_test & (lab.ancestry == g)).sum())] for g in GROUPS},
                    "bcause_pct_called": {t: round(100 * float((bpred == t).mean()), 1) for t in TYPES},
                    "bcause_pct_basal_by_batch": {b_: [round(100 * float((bpred[batch == b_] == "Basal").mean()), 1), int((batch == b_).sum())]
                                                  for b_ in sorted(batch.unique())}}
    pd.DataFrame({"sample_id": BC.index, "model": name, "batch": batch.values, "pred": bpred.values}
                 ).to_csv(f"{RES}/predictions/bcause_{name}.csv", index=False)
results["bcause"] = bc_out

pd.concat(pred_rows).to_csv(f"{RES}/predictions/subtype_predictions.csv", index=False)
json.dump(results, open(f"{RES}/results.json", "w"), indent=1)
print("Wrote results/results.json and results/predictions/")
