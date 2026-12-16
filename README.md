# Breast_Cancer_Detection
# Breast Cancer Classification: Model Comparison

A Data Mining project that compares three machine-learning models (Logistic Regression, SVM and Decision Tree) for classifying breast tumor samples as **Malignant** or **Benign**, with an interactive Streamlit web app.

> **Educational project only. This is NOT a diagnostic tool.** Do not enter real patient data or use the output for medical decisions.

## Live demo

https://breastcancerdetection-dgyz7cvpbmc4n4udad7cwc.streamlit.app

The app runs on Streamlit Community Cloud's free tier, so it goes to sleep after about 12 hours without visitors. If you see a "this app has gone to sleep" page, click **Yes, get this app back up!** and wait a minute or two.

## What the app does

- **Predict & compare:** shows predictions from **Logistic Regression** and **SVM** side by side, with P(Benign) and P(Malignant). You can pick a held-out test sample, set the 9 features with sliders, or upload a CSV. The star marks the model that wins the cross-validation selection rule.
- **Test-set performance:** metrics table, cross-validation results, confusion matrices and ROC curves for all three models, computed live from the saved models and the held-out test set.

## Dataset

[Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original) from the UCI Machine Learning Repository (downloaded with `ucimlrepo`).

- 9 features, each a whole-number score from 1 to 10: `clump_thickness`, `cell_size_uniformity`, `cell_shape_uniformity`, `marginal_adhesion`, `epithelial_cell_size`, `bare_nuclei`, `bland_chromatin`, `normal_nucleoli`, `mitoses`
- Original labels: class 2 = Benign, class 4 = Malignant. In the models: **Malignant = 1** (positive class), Benign = 0.
- 691 samples after cleaning: 453 Benign (65.6%) and 238 Malignant (34.4%).

## Preprocessing

- `bare_nuclei` has 16 missing values, filled with the **column median** (`SimpleImputer`) inside each model's Pipeline, so it is fitted on training data only.
- 8 repeated records with the **same ID** were removed. Rows with identical measurements but different IDs were kept, because they are different patients.
- The ID column was dropped (it is not a measurement).
- `StandardScaler` is used for Logistic Regression and SVM; the Decision Tree does not need scaling.
- Stratified 80/20 train/test split (`random_state=42`): 552 training and 139 test samples.

## Method

1. Three Pipelines (imputer + optional scaler + model): Logistic Regression, SVM (RBF kernel) and Decision Tree.
2. 5-fold stratified cross-validation on the **training set only**.
3. The final model is chosen by a fixed rule before looking at the test set: highest CV **recall**, then F1, then ROC-AUC. Recall comes first because a missed malignant sample (false negative) is the costliest error.
4. One evaluation on the held-out test set.

## Results

**Cross-validation (training set, 5 folds)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM | 0.9638 | 0.9337 | 0.9632 | 0.9480 | 0.9895 |
| Logistic Regression | 0.9692 | 0.9535 | 0.9579 | 0.9553 | 0.9947 |
| Decision Tree | 0.9348 | 0.9444 | 0.8632 | 0.9002 | 0.9177 |

**Held-out test set (139 samples: 48 Malignant, 91 Benign)**

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | FN | FP |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9640 | 0.9778 | 0.9167 | 0.9890 | 0.9462 | 0.9970 | 4 | 1 |
| SVM | 0.9712 | 0.9783 | 0.9375 | 0.9890 | 0.9574 | 0.9922 | 3 | 1 |
| Decision Tree | 0.9353 | 0.9333 | 0.8750 | 0.9670 | 0.9032 | 0.9210 | 6 | 3 |

**Takeaways**

- The **SVM** was selected by the predefined rule (highest CV recall). It and Logistic Regression perform very similarly: the difference on the test set is a single sample (3 vs 4 missed malignant cases), and Logistic Regression is higher on most other CV metrics.
- The Decision Tree is the weakest and overfits: 1.00 training accuracy versus 0.9348 in cross-validation.

## Repository structure

| File | Description |
|---|---|
| `app.py` | Streamlit application |
| `requirements.txt` | Python dependencies (scikit-learn is pinned to the version used for training) |
| `all_models.joblib` | The three fitted pipelines |
| `test_data.csv` | The 139 held-out test samples with true labels |
| `cv_results.csv` | Cross-validation results used for model selection |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use Python 3.12 (the saved models were trained with scikit-learn 1.6.1; other scikit-learn versions may not load them correctly).

## Limitations

- Small dataset (691 samples) from a single source, with no external validation.
- Metrics come from one train/test split of 139 samples, so they can change with a different split.
- Identical measurements from different patients may appear in both the training and test sets, which can make results slightly optimistic.
- No extensive hyperparameter tuning.
- Even the best models miss some malignant samples (3 of 48 on the test set), so this is not suitable for real screening.
