# Predicting Diabetes from Self-Reported Health Indicators

DS 4021 final project. We train and compare machine learning models that predict diabetes from self-reported health, lifestyle and socioeconomic survey indicators, and identify which model performs the best.

## Repository Contents

### Software and Platform
- Python 3.13.18, Jupyter Notebook
- Packages: pandas, numpy, scikit-learn 1.6.1, matplotlib, seaborn, PyTorch
- Operating system/environment: Windows 10/11 (VS Code, local) and Linux via Google Colab

### Documentation Map
```
ds4021_finalproject/
├── README.md              This file
├── final_report.pdf       Final report
├── split_data.py          Creates the train/reporting split
├── Data/
│   ├── X_train.csv        Training features (80%, 202,944 rows)
│   ├── y_train.csv        Training labels
│   ├── X_report.csv       Reporting-set features (20%, 50,736 rows), held out
│   └── y_report.csv       Reporting-set labels, held out
├── NOTEBOOKS/
│   ├── 01_descriptive_analysis.ipynb              Descriptive analysis (Nathaniel)
│   ├── macyrm_ensemble_methods.ipynb              Bagging + boosting models (Macy)
│   ├── nathaniel_logistic_regression_svm.ipynb    Penalized logistic regression + SVM (Nathaniel)
│   ├── ava_neural_network.ipynb                   Neural network in PyTorch (Ava)
│   └── final_model.ipynb                          Final evaluation of the selected model on the reporting set (Ava)
└── OUTPUT/                Saved tables and model outputs
    ├── nhorton06_linear_svm_results.csv           CV results, logistic regression + SVM
    ├── macyrm_ensemble_results.csv                CV results, random forest + gradient boosting
    ├── nn_tuning_results.csv                  CV results for each neural network configuration
    ├── nn_best_per_fold.csv                   Per-fold metrics for the best neural network
    ├── nn_oof_predictions.csv                 Out-of-fold predictions for the best neural network
    ├── nn_cv_summary.csv                      CV results, neural network
    ├── nn_final_model.pt                      Final neural network weights
    ├── group_cv_comparison.csv                CV metrics for all 5 models
    └── final_model_report_metrics.csv         Selected model's CV vs reporting set metrics
```

### Group Member Responsibilities
| Member | Individual modeling assignment | Group tasks |
|---|---|---|
| Nathaniel Horton | Penalized linear & SVM | Repo Formatting, Descriptive Analysis Notebook, Report Intro & Dataset Description |
| Macy Moore | Bagging-type & boosting-type | Repo Management, Linear and Ensemble Method Report Comparisons |
| Ava Lawless | Neural network | Neural Network, Final Evaluation Notebook, Model Discussion/Comparison |

## Data
Source: [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) on Kaggle, a cleaned subset of the CDC's 2015 BRFSS survey. We use `diabetes_binary_health_indicators_BRFSS2015.csv` (253,680 rows, 21 features).

`split_data.py` makes an 80/20 split stratified on `Diabetes_binary` with `random_state=42`. The reporting set (`Data/X_report.csv`, `Data/y_report.csv`) was created in the prerequisite assignment and has not been opened or regenerated since. It is used only in the final evaluation notebook. All modeling uses `Data/X_train.csv` and `Data/y_train.csv`.

**Run Order**: descriptive notebook, the 3 model notebooks (any order), then the final evaluation notebook
