# Reproducibility guide

## Current reproducibility status

The public repository currently provides a Colab notebook snapshot. It is **not yet independently executable in a fresh runtime**, because the notebook depends on files and a Python module stored outside this repository in Google Drive.

Before reporting the repository as fully reproducible, archive the exact dependency module, document data versions and permissions, pin package versions, and test the workflow from a clean Colab runtime.

## 1. Runtime and Python packages

The notebook uses Google Colab and imports, among others:

- NumPy, pandas, SciPy
- scikit-learn
- statsmodels
- Matplotlib
- pyreadstat and openpyxl
- diptest and Optuna
- PyArrow (for Parquet read/write support)

The root `requirements.txt` lists the identified direct dependencies but does not pin versions. The original notebook does not record a complete tested environment lockfile. Do not claim bit-for-bit reproducibility until a tested environment is recorded.

## 2. External project module

The repository now includes `pipeline.py` at its root. The notebook nevertheless prepends this Google Drive path before importing it:

```python
sys.path.insert(0, "/content/drive/MyDrive/ASCE-Diab")
import pipeline as pl
```

Because that path is inserted at the front of Python's module search path, a separate Drive copy can take precedence over the repository copy. The notebook also contains a cell that asks the user to upload a new `pipeline.py` from their computer.

**Required action:** ensure the exact, author-approved repository version of `pipeline.py` is the one imported during execution. Either copy the current repository file into `/content/drive/MyDrive/ASCE-Diab/pipeline.py` or change the notebook import path to the repository checkout. Record the commit hash for the module and re-run the affected analyses if the module changes. Do not assume the Drive copy and GitHub copy are identical.

## 3. Expected input data and folders

The notebook uses the Google Drive base directory:

```text
/content/drive/MyDrive/PhD_Diabetes_XAI/datasets/
```

The code expects the following data sources and structures.

### USA — NHANES

The notebook downloads or reads NHANES XPT files for two periods:

- 2017–March 2020 pre-pandemic files, with `P_` prefixes.
- 2021–2023 files, with `_L` suffixes.

Files referenced include demographic, HbA1c, glucose, body measurement, blood pressure, diabetes questionnaire, physical activity, smoking, alcohol, and medical-condition files. Exact file names are specified in the notebook cells.

### South Korea — KNHANES

The notebook reads 2021, 2022, and 2023 SAS data files from a folder corresponding to the KNHANES download, then combines the annual extracts. The original download and its access conditions must be documented by the researcher.

### Iraq — STEPS 2015

The notebook reads a Stata file at:

```text
datasets/العراق/irq2015.dta
```

This file is not included in the GitHub repository. Its provenance, access permission, codebook, and version should be recorded before a public reproducibility release.

## 4. Derived files expected by later notebook steps

The workflow creates and subsequently reads intermediate files under:

```text
datasets/alt_paper/
```

Important examples include:

- `nhanes_2017_23_cohort.parquet`
- `knhanes_2021_23_cohort.parquet`
- `iraq_steps2015_cohort.parquet`
- `harmonized_3country.parquet`

Additional CSV tables, diagnostic text files, and figures are produced by later steps. Run the data-inspection and cohort-construction cells before running the downstream analysis cells.

## 5. Notebook execution order

The notebook contains staged cells for:

1. Inspecting source files and variable names.
2. Constructing the USA and Korea cohorts.
3. Constructing the Iraq STEPS cohort.
4. Harmonising common predictors and outcomes.
5. Running dry-run checks.
6. Running cross-country and leave-one-country-out model evaluation.
7. Evaluating conformal referral and subgroup/equity metrics.
8. Running SVM optimisation and sensitivity analyses.
9. Producing clustering diagnostics, tables, and figures.
10. Running revision and reporting checks.

Run the notebook sequentially. Some cells intentionally expect outputs from earlier cells and are not standalone.

## 6. Data protection

Do not commit participant-level datasets, restricted survey microdata, credentials, Google Drive exports, or confidential records to this public repository. The `.gitignore` excludes common raw-data and derived-data extensions, but it is not a substitute for reviewing every staged file before committing.

Only share aggregate outputs after checking disclosure risk and the source data's terms of use.

## 7. Checklist for a reproducible release

- [ ] Confirm the exact final notebook version and its execution outputs.
- [ ] Add the exact `pipeline.py` or tracked replacement source modules.
- [ ] Document official source-data URLs, versions, access dates, and terms.
- [ ] Document the Iraq STEPS data provenance and permission to use.
- [ ] Record variable mappings, outcome definitions, and eligibility criteria.
- [ ] Record survey weights, strata, and PSU handling for each country.
- [ ] Pin Python and package versions in a tested environment file.
- [ ] Record random seeds, train/test definitions, and hyperparameter budgets.
- [ ] Re-run from a clean runtime and verify every table and figure against the manuscript.
- [ ] Add a tagged GitHub release and archive that exact release with Zenodo.

Until this checklist is completed, describe this repository as a **research code and notebook snapshot**, not a complete independent reproduction package.
