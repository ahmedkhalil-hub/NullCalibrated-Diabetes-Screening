# Methods map for the research notebook

This document maps the principal analysis components visible in the current notebook. It is a navigation aid, not a substitute for the manuscript's formal statistical methods section.

## Data and cohort construction

The notebook contains staged inspection and cohort-construction code for NHANES (USA), KNHANES (South Korea), and Iraq STEPS 2015. It harmonises common candidate predictors including age, waist circumference, BMI, systolic and diastolic blood pressure, sex, smoking, alcohol, and education-related variables.

Laboratory variables, including HbA1c and fasting glucose, appear in cohort construction and outcome/sensitivity analyses. The manuscript must distinguish clearly between (a) predictors used by the non-laboratory screening model and (b) laboratory reference outcomes used to define or evaluate dysglycaemia.

## Transportability

The notebook includes leave-one-country-out (LOCO) evaluation and selected direct cross-country transport comparisons. It also evaluates adaptation approaches, including importance weighting and local recalibration, on target-country data.

## Model evaluation

Visible metrics include AUROC, precision–recall AUC, Brier score, calibration intercept and slope, observed-to-expected ratio, and comparisons using paired DeLong tests. The notebook also includes logistic-regression and optimised-SVM comparisons.

## Null-referenced clustering

The clustering section compares observed silhouette values with a Gaussian null reference having the same covariance structure and reports additional clustering diagnostics, including dip-test p-values and conventional internal validation indices.

The final manuscript should specify the null-generation procedure, number of simulations/permutations, random seeds, selection of cluster counts, and multiplicity handling.

## Conformal referral and equity

The notebook includes conformal coverage/referral diagnostics, subgroup analyses, and fairness-related comparisons within country. It also contains exploratory age-stratified/Mondrian analyses and sensitivity checks.

The final manuscript should state the calibration data, conformity score, target coverage, exchangeability assumptions, subgroup definitions, and uncertainty intervals. Distinguish exploratory analyses from pre-specified analyses.

## Interpretation limits

The notebook is a research workflow snapshot that relies on external files and a separately stored `pipeline.py`. The presence of a code cell or stored output does not by itself establish that all analyses are validated, statistically prespecified, or fully reproducible. All reported estimates must be regenerated and reconciled with the final manuscript before publication.
