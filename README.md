# Breast Cancer Ancestry ML Project

Intro to Genomic Information Science & Technology, final project (team 2).
Alekhya Kosuru (ak5495), Kavya Amrutham (ka3041), Karma Williams (kjw2176), Reece Ollivierre (reo2118).

## Layout
- `modeling/models.py`: subtype models (logistic regression, random forest) with and without the PAM50 genes, the 76 vs 76 sample-size test, ancestry reweighting, Cox recurrence models (C-index by ancestry), and the B-CAUSE check.
- `modeling/prof_suggestions.py`: GSE268851 outside check (Black vs White triple-negative tumors), error odds by ancestry adjusted for subtype, age and stage, and a Cox model of ancestry adjusted for the same.
- `modeling/gap_bootstrap.py`: 95% bootstrap interval for the European minus African gap in balanced accuracy.
- `modeling/*.json`: results as run.
- `predictions/`: every prediction, for the evaluation.
  - `subtype_predictions.csv`: one row per patient per model. Columns: patient_id, model (logreg or rf), setting (with_pam50, without_pam50, trained_on_European_76, trained_on_African_76, reweighted_without_pam50), split (test, or oof = out-of-fold by fold_subtype), true, pred, ancestry, race, prob_LumA to prob_Normal.
  - `recurrence_cox_*.csv`: out-of-fold risk score per patient (fold_recurrence), with pfs_months, pfs_event, ancestry, fold.
  - `bcause_*.csv`, `gse268851_*.csv`: the subtype called for each outside tumor.

## Data (not in the repo)
Put these in one folder and pass it to each script:
- `tcga_brca_outputs/`: the team's prepared data (`tcga_brca_outputs.zip`, made by the data-prep notebook from cBioPortal `brca_tcga_pan_can_atlas_2018` and B-CAUSE).
- `raw_data/pancan_mrna.txt`: cBioPortal `brca_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt` (for the GSE268851 gene matching).
- `gse268851/`: `GSE268851_TNBC_Study_RawCounts.txt.gz` and `GSE268851_series_matrix.txt.gz` (as `series_matrix.txt.gz`) from GEO.

```
pip install -r requirements.txt
python modeling/models.py <data folder>
python modeling/prof_suggestions.py <data folder>
python modeling/gap_bootstrap.py <data folder>
```
Outputs go to `<data folder>/results/`. Seed 42 throughout; the split and folds are the team's.
