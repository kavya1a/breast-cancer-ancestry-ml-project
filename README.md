# Breast Cancer Ancestry ML Project

Intro to Genomic Information Science & Technology, final project (team 2).
Alekhya Kosuru (ak5495), Kavya Amrutham (ka3041), Karma Williams (kjw2176), Reece Ollivierre (reo2118).

## Layout
- `data_prep/data_prep.ipynb`: builds the team's prepared data from public sources. It downloads TCGA breast cancer (cBioPortal brca_tcga_pan_can_atlas_2018, plus brca_tcga for ER/PR/HER2) and B-CAUSE (figshare). It then defines the cohort (981 patients), labels (PAM50 subtype, PFS, genetic ancestry, race) and confounders; makes the 70/30 split stratified by subtype × ancestry, the two sets of 5-fold CV folds (fold_subtype, fold_recurrence) and the 76-patient European downsample; selects genes on training patients only; builds Table 1 and the hospital-site check; and ranks TCGA and B-CAUSE genes on a shared scale. Writes tcga_brca_outputs/ (13 files; README inside) and raw_data/.
- `figures/`: cohort flowchart (Figure 1) and Table 1, fig1_ancestry_performance.png, fig2_confusion_by_ancestry.png, scorecard.csv for the report.
- `modeling/models.py`: subtype models (logistic regression, random forest) with and without the PAM50 genes, the 76 vs 76 sample-size test, ancestry reweighting, Cox recurrence models (C-index by ancestry), and the B-CAUSE check.
- `modeling/prof_suggestions.py`: GSE268851 outside check (Black vs White triple-negative tumors), error odds by ancestry adjusted for subtype, age and stage, and a Cox model of ancestry adjusted for the same.
- `modeling/gap_bootstrap.py`: 95% bootstrap interval for the European minus African gap in balanced accuracy.
- `modeling/*.json`: results as run.
- `predictions/`: every prediction, for the evaluation.
  - `subtype_predictions.csv`: one row per patient per model. Columns: patient_id, model (logreg or rf), setting (with_pam50, without_pam50, trained_on_European_76, trained_on_African_76, reweighted_without_pam50), split (test, or oof = out-of-fold by fold_subtype), true, pred, ancestry, race, prob_LumA to prob_Normal.
  - `recurrence_cox_*.csv`: out-of-fold risk score per patient (fold_recurrence), with pfs_months, pfs_event, ancestry, fold.
  - `bcause_*.csv`, `gse268851_*.csv`: the subtype called for each outside tumor.
- `evaluation/`: evaluation of subtype predictions and outside checks.
  - commands to run:
    - python evaluation/evaluate.py --group ancestry     # main analysis
    - python evaluation/evaluate.py --group race         # backup analysis
    - python evaluation/outside_checks.py                # GSE268851 + B-CAUSE batches

## Data (not in the repo)
Put these in one folder and pass it to each script:
- `tcga_brca_outputs/`: the team's prepared data (`tcga_brca_outputs.zip`, made by the data-prep notebook from cBioPortal `brca_tcga_pan_can_atlas_2018` and B-CAUSE).
- `raw_data/pancan_mrna.txt`: cBioPortal `brca_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt` (for the GSE268851 gene matching).
- `gse268851/`: `GSE268851_TNBC_Study_RawCounts.txt.gz` and `GSE268851_series_matrix.txt.gz` (as `series_matrix.txt.gz`) from GEO.

**To make the data:** run `data_prep/data_prep.ipynb` in Colab with the data folder as the working directory (*Runtime → Run all*, ~5 min). It creates `tcga_brca_outputs/` and `raw_data/pancan_mrna.txt`. Steps 11–12 save to Google Drive and are optional outside Colab. Or just unzip the shared `tcga_brca_outputs.zip`.

```
pip install -r requirements.txt
python modeling/models.py <data folder>
python modeling/prof_suggestions.py <data folder>
python modeling/gap_bootstrap.py <data folder>
```
Outputs go to `<data folder>/results/`. Seed 42 throughout; the split and folds are the team's.
