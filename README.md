# Diabetes Prediction Using Machine Learning (NHANES)

University Data Mining project (Project 7). The notebook predicts the existing binary `Target` column of an NHANES-based dataset (52,390 records, 45 columns) from clinical and laboratory measurements. It includes a Streamlit app and the three bonus features.

## Contents
| File / folder | Purpose |
|---|---|
| `Final_Diabetes_Prediction_Project.ipynb` | Complete notebook (already executed, outputs included) |
| `diabetes_utils.py` | Shared helpers: structure check, **data quality report**, `IQRCapper`, **`FeatureEngineer`**, pipeline builder, input validation, **PDF builder** |
| `app.py` | Streamlit app (upload, explore, clean, visualise, predict, export) |
| `data/Diabetes-NHANESDataset.csv` | Original dataset (unchanged) |
| `outputs/` | Files produced by the notebook: `best_model.joblib`, `model_meta.json`, `model_comparison.csv`, `subgroup_evaluation.csv`, `Diabetes_Project_Report.pdf`, `figures/` |
| `requirements.txt` | Dependencies |

## Installation
Python 3.10+ is recommended (tested with Python 3.12; pandas 3.x, scikit-learn 1.9/1.10, numpy 2.5).
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run the notebook
```bash
jupyter lab Final_Diabetes_Prediction_Project.ipynb     # then Kernel > Restart & Run All
```
Run it from the project folder (it reads `data/Diabetes-NHANESDataset.csv` and writes to `outputs/`). Runtime on a single CPU core is about 3–4 minutes. All random states are fixed (`42`), so results are reproducible.

## Run the app
```bash
streamlit run app.py
```
Sections: Dashboard, Data Explorer, Data Quality & Cleaning, Visualization, Machine Learning & Prediction, Export. The default dataset is loaded automatically; any CSV/Excel file can be uploaded. The prediction page needs `outputs/best_model.joblib` (included; recreated when the notebook is run) and only works on data that has a binary `Target` and an `SEQN` column; other datasets get a clear message and can still be explored, cleaned, visualised and exported.

## Notebook sections
1. Setup and loading · 2. Data understanding, **target and SEQN investigation**, **automatic data quality report (bonus A)** · 3. Cleaning · 4. Outlier detection · 5. EDA and **leakage investigation** · 6. Group-aware split · 7. Missing-value shortcut test · 8. **Automated feature engineering (bonus C)** · 9. Pipelines and tuning (Logistic Regression, Decision Tree, KNN, SVM, Random Forest, Gradient Boosting) · 10. Evaluation (accuracy, precision, recall, F1, confusion matrices, ROC/AUC) · 11. **Ensemble learning** · 12. Realism and leakage checks · 13. Prediction function · 14. **PDF report (bonus B)** · 15. Summary.

## Bonus features
* **Automatic data quality report** – `du.data_quality_report(df)` works on any DataFrame (dimensions, missing values, duplicates, dtypes, statistics, IQR outliers, list of issues). Also in the app (Data Quality page) and as a PDF.
* **PDF report** – built from the real notebook variables with ReportLab: `outputs/Diabetes_Project_Report.pdf`.
* **Automated feature engineering** – five features (TG/HDL ratio, non-HDL cholesterol, pulse pressure, log insulin, waist/BMI) are created automatically when their source columns exist, inside the pipeline. Compared with/without using group-aware CV on training data only.

## Important notes
**Target is not documented.** The supplied files contain no data dictionary, so the meaning of `Target` could not be verified. It is never changed (checked in the notebook). Evidence in the data: it is identical in all 7,070 pairs of records that share an `SEQN`, although the two records of a pair look like different people (BMI correlation ≈ −0.1). This suggests `Target` may have been assigned by `SEQN`, so some label noise is possible. This is an inference, not a verified fact.

**Excluded from all main models:** `Target` (label only), `SEQN`, `SEQN_new`, `SDDSRVYR` (survey-cycle code), `LBXGLU`, `LBXGLUSI`, `LBXSGL`. (`LBXGLUSI` was already removed in cleaning as an SI-unit duplicate.)

**Leakage prevention.** Group-aware splitting (`StratifiedGroupKFold` on `SEQN`, 80/20) and group-aware 3-fold CV for tuning; imputation, capping, scaling and encoding live in Scikit-learn Pipelines fitted on training data only; the test set is used only after the model is chosen by training cross-validation; verification checks are printed in notebook Section 12.

**Missingness shortcut (main caveat).** When laboratory values are missing, `Target` is almost always 1 (e.g. 98.9 % when `LBXGLU` is missing). Models can exploit this even after imputation. Results of the run in this package: headline test ROC-AUC ≈ 0.89 (Gradient Boosting; Random Forest equal), but only ≈ 0.77 (precision ≈ 0.39, recall ≈ 0.42) on test records whose laboratory values were measured. The second number is the more realistic one. We cannot claim that leakage is completely eliminated.

**Other limitations.** No age or sex variables; one train/test split; small tuning grids; SVM trained on a 25 % training subsample (its cost grows quickly with data size); predictions from sparse input are unreliable (the app warns when fewer than 70 % of inputs are given).

**Predictions are educational and not a medical diagnosis.**

## What was tested
* Notebook executed top to bottom in a fresh virtual environment (no errors, ~3 min); verification checks in Section 12 all pass.
* Streamlit app tested with Streamlit's `AppTest` harness (all pages, cleaning form, prediction, invalid/sparse input, data-quality PDF, upload of a different CSV) and started with `streamlit run`. It was not exercised in a real browser.
* Flexibility test: the generic parts (quality report, explorer, cleaning, charts, export) were run on scikit-learn's bundled breast-cancer dataset (not used during development); the diabetes model correctly refuses it because it has no `Target`/`SEQN` structure.
* The prediction interface re-uses the saved training pipeline; identifier and glucose inputs are rejected.
