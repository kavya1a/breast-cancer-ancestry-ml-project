# Breast Cancer Ancestry ML Project

Intro to Genomic Information Science & Technology, final project (team 2).
Alekhya Kosuru (ak5495), Kavya Amrutham (ka3041), Karma Williams (kjw2176), Reece Ollivierre (reo2118).

## Layout
- `modeling/models.py`: subtype models (logistic regression, random forest) with and without the PAM50 genes, the 76 vs 76 sample-size test, ancestry reweighting, Cox recurrence models (C-index by ancestry), and the B-CAUSE check.
- `modeling/prof_suggestions.py`: GSE268851 outside check (Black vs White triple-negative tumors), error odds by ancestry adjusted for subtype, age and stage, and a Cox model of ancestry adjusted for the same.
- `modeling/*.json`: results as run.

## Data (not in the repo)
Put these in one folder and pass it to each script:
- `tcga_brca_outputs/`: the team's prepared data (`tcga_brca_outputs.zip`, made by the data-prep notebook from cBioPortal `brca_tcga_pan_can_atlas_2018` and B-CAUSE).
- `raw_data/pancan_mrna.txt`: cBioPortal `brca_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt` (for the GSE268851 gene matching).
- `gse268851/`: `GSE268851_TNBC_Study_RawCounts.txt.gz` and `GSE268851_series_matrix.txt.gz` (as `series_matrix.txt.gz`) from GEO.

```
pip install -r requirements.txt
python modeling/models.py <data folder>
python modeling/prof_suggestions.py <data folder>
```
Outputs go to `<data folder>/results/`. Seed 42 throughout; the split and folds are the team's.
