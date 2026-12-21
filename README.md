# Corporate Financial Risk Analysis & Decision Support System

An academic prototype for corporate financial risk analysis. This repository contains the **Student 1** package: dataset preparation, financial health assessment, bankruptcy risk prediction, cash-flow forecasting, and expense anomaly detection.

## Project Goals

- Assess corporate financial health from standard ratios.
- Predict one-year-ahead bankruptcy risk using the Polish Companies Bankruptcy dataset.
- Forecast monthly cash flow for synthetic companies.
- Detect anomalous expenses in a synthetic general ledger.
- Hand over a tested, reproducible base for Student 2 (customer and supplier risk, crisis detection, stress testing, SHAP explanations, and the Gradio application).

## Technology Stack

Python 3.12.10, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, SciPy 1.18.1, statsmodels 0.15.0, joblib 1.6.0, openpyxl 3.15, Matplotlib, pytest 9.2.0, pytest-cov 7.1.0. Planned for Student 2: Gradio, Plotly, SHAP, SQLite.

Excluded by project decision: Streamlit and XGBoost. The bankruptcy classifier uses SVM instead.

## Project Structure

```
corporate_financial_ai/
├── data/
│   ├── raw/polish/          # Downloaded UCI ARFF files
│   ├── processed/           # Preprocessed data and module outputs
│   └── synthetic/           # Synthetic cash-flow and expense ledgers
├── students/
│   ├── student_1/           # Modules owned by Student 1
│   └── student_2/           # Modules owned by Student 2
├── shared/                  # Utilities used by both students
├── models/                  # Saved joblib models
├── notebooks/               # Exploration notebooks
├── database/                # SQLite database (Student 2 integration)
├── reports/                 # Final reports
├── tests/                   # pytest suite
├── pipeline.py              # Runs the Student 1 modules end to end
├── pytest.ini
└── README.md
```

## Setup

1. Create and activate the virtual environment with Python 3.12:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   ```

2. Install the dependencies:

   ```powershell
   pip install pandas==3.1.2 numpy==2.5.5 scikit-learn==1.10.0 scipy==1.18.1 statsmodels==0.15.0 joblib==1.6.0 openpyxl==3.15 matplotlib pytest==9.2.0 pytest-cov==7.1.0
   ```

3. Open the project in VS Code. The `.vscode/settings.json` file adds `students`, `students/student_1`, and `shared` to `python.analysis.extraPaths`.

## Running the Pipeline

Run everything from the project root:

```powershell
python pipeline.py
```

This runs, in order: `generate_synthetic`, `generate_expenses`, `cashflow_forecast`, `expense_anomaly`, and `risk_prediction`.

To download the raw dataset on its own:

```powershell
python students\student_1\download_data.py
```

## Resource Constraint

To keep the system responsive, every model that supports parallelism uses **`n_jobs=2`**. This applies to the Random Forest, the risk tuning scripts, and the Isolation Forest. Do not use `n_jobs=-1` in this project.

## Module Summary

### Dataset Preparation

- Source: Polish Companies Bankruptcy dataset (UCI Machine Learning Repository), 1-year forecast horizon.
- `Attr37` is dropped because of excessive missing values. All other attributes are imputed with the training median.
- A stratified train/test split is used, preserving the bankruptcy rate of about **3.8%**.
- `preprocess()` returns `(train, test, imputer)`.

### Financial Health Assessment

- Six ratios are used: Attr1, Attr7, Attr4, Attr46, Attr2, and Attr6. Attr2 (debt ratio) is inverted so that higher values mean healthier companies.
- Companies are split into High, Medium, and Low risk categories using tercile cut-offs of **29.26** and **37.41**.
- Observed test-set bankruptcy rates: High **8.71%**, Medium **2.37%**, Low **0.67%**.

### Corporate Risk Prediction

Threshold tuning uses out-of-fold training predictions to avoid leaking test data.

| Model | Key result | Notes |
|---|---|---|
| Decision Tree | Best CV PR-AUC **0.4384**, test F1 **0.6506** | Tuned threshold 0.9881. Selected as the main model. |
| Random Forest | Highest ROC-AUC **0.9187**, test F1 **0.3750** | Fixed threshold 0.5. `n_jobs=2`. |
| SVM | Test F1 **0.4746** | Tuned C=30, threshold 0.1797. Uses `QuantileTransformer` and `CalibratedClassifierCV` in place of the deprecated `probability=True`. |
| Logistic Regression | CV PR-AUC **0.2345** | Baseline. |

### Cash-Flow Forecasting

- Synthetic data: 500 companies over 36 months.
- Holt-Winters exponential smoothing achieved MAE **34,612** and RMSE **41,229**.

### Expense Anomaly Detection

- Synthetic ledger: 72,000 rows, 2.08% anomalies.
- Model: Isolation Forest, trained on the first 30 months and evaluated on the last 6.
- Holdout results (12,000 rows, 238 anomalies): ROC-AUC **1.0**, precision **1.0**, recall **0.9832**, F1 **0.9915**, 234 flagged.
- Per-category recall: rent 0.983, salaries 0.977, supplies 0.985, utilities 0.986.
- Features are computed relative to each company-category history learned from training months only. Unseen company-category pairs receive neutral features (0). The standard deviation is floored at 0.05 to prevent unstable z-scores.

**Limitation:** The perfect ROC-AUC reflects how the synthetic anomalies were generated, which makes them easy to separate. It should not be read as real-world performance.

## Testing

Run the full test suite from the project root:

```powershell
pytest
```

Run it with coverage:

```powershell
pytest --cov=students/student_1 --cov-report=term-missing
```

Test files are in `tests/`. Unit tests cover the preprocessing, financial health, risk prediction, risk tuning, cash-flow forecasting, expense anomaly detection, and dataset download modules. `test_integration.py` runs the full pipeline.

## Handover to Student 2

Student 2 should start from the saved artifacts rather than rerunning Student 1's code:

- `models/expense_anomaly_iforest.joblib`: Isolation Forest model, company-category statistics, and feature list.
- `data/processed/expense_anomaly_flags.csv`: Expense rows with anomaly scores and flags.
- `data/processed/expense_anomaly_results.csv`: Holdout metrics.
- Risk prediction and cash-flow outputs in `data/processed/` and `models/`.

Student 2's work should use the same `n_jobs=2` limit.

## Future Work

- Validate the bankruptcy models on the Taiwan Bankruptcy dataset.
- Replace synthetic expense anomalies with a realistic or anonymised ledger to test performance more fairly.
- Address the standard deviation and median-based training statistics limitations in the expense module.
- Complete Student 2 modules and the Gradio application.

## Author

Student 1, Corporate Financial Risk Analysis & Decision Support System.
