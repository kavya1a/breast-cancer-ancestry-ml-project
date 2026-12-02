"""Professor Yang's suggestions (email 17 + 23 Nov) that sit in the modeling part.

A. GSE268851 (his 23 Nov suggestion): 253 triple-negative tumors, 128 Black + 125 White women,
   full transcriptome. A second outside check that, unlike B-CAUSE, has both groups and every gene.
   Same recipe as the team's B-CAUSE prep: genes shared with filtered TCGA, top 5,000 by variance
   on TCGA training patients, within-tumor ranks, train on TCGA train split, % called Basal by race.
B. Confounders (17 Nov: "tumor subtype distribution, clinical characteristics, and sample size"):
   B1. Is a patient's subtype call more often wrong with African ancestry once subtype, age and
       stage are held fixed? Logistic regression of "wrong" on those, using out-of-fold calls.
   B2. Recurrence: does ancestry predict progression after subtype, age and stage? Cox model.
Run: .venv-bio/bin/python -I prof_suggestions.py <project dir>
"""
import os, sys, gzip, json, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
D = sys.argv[1]; OUT = f"{D}/tcga_brca_outputs"; RES = f"{D}/results"
SEED = 42; TYPES = ["LumA", "LumB", "Basal", "Her2", "Normal"]
lab = pd.read_csv(f"{OUT}/labels.csv", index_col="patient_id")
train = lab.set == "train"
res = {}

# ---- A. GSE268851 -------------------------------------------------------------------------
# Full filtered TCGA matrix, rebuilt exactly as data_prep_v2 cell 10f does.
e = pd.read_csv(f"{D}/raw_data/pancan_mrna.txt", sep="\t").dropna(subset=["Hugo_Symbol"]).drop(columns="Entrez_Gene_Id")
e = e.groupby("Hugo_Symbol").mean()[lab.sample_id].T
e.index = lab.index
e = np.log2(e.clip(lower=0) + 1)
expr = e.loc[:, (e >= 1).mean() >= 0.20]
assert expr.shape[1] == 17646

g = pd.read_csv(f"{D}/gse268851/GSE268851_TNBC_Study_RawCounts.txt.gz", sep="\t", index_col=0)
g = g[~g.index.duplicated()]
cpm = g / g.sum() * 1e6                      # library-size normalise; ranks make the scale moot
G = np.log2(cpm + 1).T
meta = {}
with gzip.open(f"{D}/gse268851/series_matrix.txt.gz", "rt") as f:
    for line in f:
        if line.startswith("!Sample_title"):
            titles = [t.strip('"').replace("_", "") for t in line.rstrip("\n").split("\t")[1:]]
        if line.startswith("!Sample_characteristics_ch1"):
            vals = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            key = vals[0].split(":")[0]
            meta[key] = [v.split(": ", 1)[1] if ": " in v else v for v in vals]
M = pd.DataFrame(meta, index=titles)
G = G.loc[G.index.intersection(M.index)]
race = M.loc[G.index, "race"]

shared = expr.columns.intersection(G.columns)
genes = expr.loc[train, shared].var().sort_values(ascending=False).index[:5000]
pam = set(pd.read_csv(f"{OUT}/pam50_genes.csv").gene)
T_r = expr[genes].rank(axis=1, pct=True)
G_r = G[genes].rank(axis=1, pct=True)
# Sanity check (same marker genes as the team's B-CAUSE check)
check = ["ESR1", "SPDEF", "AGR2", "FOXC1", "EN1", "SFRP1"]
sanity = pd.DataFrame({"TCGA LumA": T_r.loc[lab.subtype == "LumA", [c for c in check if c in genes]].median(),
                       "TCGA Basal": T_r.loc[lab.subtype == "Basal", [c for c in check if c in genes]].median(),
                       "GSE268851": G_r[[c for c in check if c in genes]].median()}).round(2)
print(sanity)
y = lab.subtype
tn = lab.triple_negative == "Yes"
A = {"n": int(len(G)), "by_race": race.value_counts().to_dict(), "shared_genes": int(len(shared)),
     "pam50_in_shared": int(len(pam & set(shared))), "sanity_median_rank": sanity.to_dict()}
for name, model in [("logreg", make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=3000, class_weight="balanced"))),
                    ("rf", RandomForestClassifier(n_estimators=500, class_weight="balanced", max_features=0.05, min_samples_leaf=5, n_jobs=-1, random_state=SEED))]:
    model.fit(T_r[train], y[train])                 # params = the ones tuned on the B-CAUSE ranked data
    p = pd.Series(model.predict(G_r), index=G_r.index)
    tcga_tn = pd.Series(model.predict(T_r[~train & tn]), index=T_r.index[~train & tn])
    A[name] = {"pct_called": {r: {t: round(100 * float((p[race == r] == t).mean()), 1) for t in TYPES} for r in ["Black", "White"]},
               "tcga_test_tn_pct_basal": round(100 * float((tcga_tn == "Basal").mean()), 1)}
    b, w = (p[race == "Black"] == "Basal"), (p[race == "White"] == "Basal")
    from scipy.stats import fisher_exact
    A[name]["basal_black_vs_white_fisher_p"] = round(float(fisher_exact([[b.sum(), (~b).sum()], [w.sum(), (~w).sum()]])[1]), 3)
    pd.DataFrame({"sample": p.index, "race": race.values, "pred": p.values}).to_csv(f"{RES}/predictions/gse268851_{name}.csv", index=False)
res["gse268851"] = A

# ---- B1. Wrong calls vs ancestry, adjusted ----------------------------------------------------
P = pd.read_csv(f"{RES}/predictions/subtype_predictions.csv")
res["adjusted_error"] = {}
for (m, s), d in P[(P.split == "oof") & P.setting.isin(["without_pam50"])].groupby(["model", "setting"]):
    d = d.set_index("patient_id").join(lab[["age", "stage"]])
    d = d[d.ancestry.isin(["European", "African"])].copy()
    d["wrong"] = (d.true != d.pred).astype(int)
    d["african"] = (d.ancestry == "African").astype(int)
    d["late_stage"] = d.stage.isin(["III", "IV"]).astype(int)
    crude = smf.logit("wrong ~ african", d).fit(disp=0)
    adj = smf.logit("wrong ~ african + C(true, Treatment('LumA')) + age + late_stage", d).fit(disp=0)
    ci = lambda f: [round(float(np.exp(x)), 2) for x in f.conf_int().loc["african"]]
    res["adjusted_error"][m] = {"crude_OR": round(float(np.exp(crude.params["african"])), 2), "crude_ci": ci(crude), "crude_p": round(float(crude.pvalues["african"]), 3),
                                "adjusted_OR": round(float(np.exp(adj.params["african"])), 2), "adjusted_ci": ci(adj), "adjusted_p": round(float(adj.pvalues["african"]), 3),
                                "n": int(len(d)), "wrong": int(d.wrong.sum())}

# ---- B2. Recurrence: ancestry after subtype, age, stage ---------------------------------------
R = lab[lab.pfs_event.notna() & (lab.pfs_months > 0) & lab.ancestry.isin(["European", "African"])].copy()
R["african"] = (R.ancestry == "African").astype(int)
R["late_stage"] = R.stage.isin(["III", "IV"]).astype(int)
R["age10"] = R.age / 10
for t in ["LumB", "Basal", "Her2", "Normal"]:
    R[t] = (R.subtype == t).astype(int)
res["cox"] = {}
for name, cols in [("crude", ["african"]), ("adjusted", ["african", "LumB", "Basal", "Her2", "Normal", "age10", "late_stage"])]:
    c = CoxPHFitter().fit(R[cols + ["pfs_months", "pfs_event"]], "pfs_months", "pfs_event")
    s = c.summary
    res["cox"][name] = {k: {"HR": round(float(s.loc[k, "exp(coef)"]), 2), "ci": [round(float(s.loc[k, "exp(coef) lower 95%"]), 2), round(float(s.loc[k, "exp(coef) upper 95%"]), 2)],
                           "p": round(float(s.loc[k, "p"]), 3)} for k in cols}
res["cox"]["n"], res["cox"]["events"] = int(len(R)), int(R.pfs_event.sum())

json.dump(res, open(f"{RES}/prof_suggestions.json", "w"), indent=1)
print(json.dumps(res, indent=1))
