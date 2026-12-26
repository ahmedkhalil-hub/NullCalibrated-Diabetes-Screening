# Null-Calibrated Clustering and Local Conformal Referral for Transportable Diabetes Screening Without Laboratory Tests

**Cross-country equity audit across the United States, South Korea, and Iraq**

This repository contains the Google Colab research notebook for the study:

> *Null-Calibrated Clustering and Local Conformal Referral for Transportable Diabetes Screening Without Laboratory Tests: An Equity Audit Across the USA, Korea and Iraq*

## Repository status

The repository contains the research notebook and its shared analysis module:

- `Null_Calibrated_Clustering.ipynb`
- `pipeline.py`

The notebook records a multi-stage analysis workflow and selected execution outputs. The shared module has now been added to this repository. The project still requires external survey data and derived files in the author's mounted Google Drive. **The notebook is not yet a self-contained, clean-environment reproduction package.**

## Study overview

The analysis workflow is designed to examine transportability of non-laboratory diabetes screening across three population settings:

- **USA:** NHANES public survey data (including the 2017–March 2020 and 2021–2023 cycles in the notebook workflow).
- **South Korea:** KNHANES 2021–2023.
- **Iraq:** Iraq STEPS 2015 survey data.

The notebook includes cohort construction and harmonisation, cross-country validation, discrimination and calibration assessment, null-referenced clustering diagnostics, conformal referral analyses, subgroup/equity analyses, and sensitivity analyses. Some analyses also compare logistic regression and optimised SVM models.

The title refers to screening without laboratory tests; however, parts of the notebook use HbA1c and fasting-glucose measurements to define or evaluate reference outcomes. These laboratory measurements should not be interpreted as required screening predictors. Please consult the manuscript and notebook for the exact predictor/outcome definitions.

## Important: external files required

The notebook references paths under Google Drive, including:

- `/content/drive/MyDrive/PhD_Diabetes_XAI/datasets/`
- `/content/drive/MyDrive/ASCE-Diab/pipeline.py`

The shared `pipeline.py` module is now included at the repository root. **Important:** the notebook prepends the Google Drive folder `/content/drive/MyDrive/ASCE-Diab` to `sys.path`; Python may therefore load a separate or older Drive copy instead of the GitHub version. When running the notebook, ensure that the repository's current `pipeline.py` is the file in that Drive folder, or update the notebook import path to point directly to the checked-out repository copy.

The notebook also reads or writes derived files under `datasets/alt_paper/`, including harmonised cohort files and intermediate outputs. These files and the original participant-level survey datasets are **not included** in this GitHub repository.

Before running the full notebook, obtain the relevant source datasets under their applicable data-use terms and place them in the expected folder structure. Do not upload restricted, licensed, confidential, or participant-level data to this public repository.

## Open in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmedkhalil-hub/NullCalibrated-Diabetes-Screening/blob/main/Null_Calibrated_Clustering.ipynb)

1. Open the notebook in Colab.
2. Review all data-source and access conditions.
3. Mount Google Drive and configure the expected paths.
4. Provide the external `pipeline.py` dependency and required derived inputs.
5. Run the notebook cells in sequence, checking each cohort and validation output.

**Do not assume that “Run all” will work in a fresh Colab session until the external dependencies and data files have been configured.**

## Main analysis components

The notebook includes code for:

- NHANES, KNHANES, and Iraq STEPS cohort inspection and construction.
- Harmonisation of candidate non-laboratory predictors across countries.
- Leave-one-country-out and cross-country transport validation.
- Discrimination and calibration metrics, including AUROC, precision–recall analysis, Brier score, calibration slope/intercept, and observed-to-expected ratio.
- Null-referenced clustering diagnostics, including silhouette comparisons against a Gaussian null and dip-test diagnostics.
- Conformal referral and coverage diagnostics.
- Subgroup analyses and equity/fairness comparisons.
- Sensitivity analyses, figures, and supplementary tables.

The exact implementation and interpretation should be verified against the notebook and the final manuscript.

## Reproducibility and reporting

For a reproducible release, the project should additionally publish or document:

- A pinned Python environment (`requirements.txt` or equivalent).
- The exact version of `pipeline.py` used in the reported experiments.
- Public source-data links, survey-cycle identifiers, variable mappings, and access dates.
- Data preprocessing and cohort flow counts.
- Random seeds, split definitions, hyperparameter-search budgets, and calibration/conformal settings.
- A complete set of scripts to regenerate every reported table and figure.
- A data dictionary and documentation of survey weights, strata, and primary sampling units.
- A clear distinction between exploratory, sensitivity, and confirmatory analyses.

Until these items are added and validated, treat this repository as a **research notebook snapshot**, not a fully reproducible software release.

## Documentation

- [Reproducibility guide](docs/REPRODUCIBILITY.md): required datasets, external dependencies, execution order, and release checklist.
- [Methods map](docs/METHODS_MAP.md): navigation guide to the analysis components in the notebook.
- [Dependency list](requirements.txt)
- [Citation metadata](CITATION.cff)

## Data availability and ethics

No participant-level data are intentionally distributed in this repository. Users are responsible for obtaining data from the original custodians and complying with their terms, institutional approvals, and applicable privacy requirements. Do not attempt re-identification.

## Citation

A formal citation and DOI will be added when the manuscript metadata and archived release are finalised. For now, cite the repository URL and the manuscript title, and include the repository version or commit hash when referring to a particular code snapshot.

## License

No open-source license has been assigned yet. All rights remain with the repository owner unless a license is added. Do not assume that the code is released under MIT or another permissive license.
