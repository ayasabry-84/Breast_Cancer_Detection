import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, ConfusionMatrixDisplay,
)

st.set_page_config(page_title="Breast Cancer Model Comparison", page_icon="🔬", layout="wide")

FEATURES = [
    "clump_thickness", "cell_size_uniformity", "cell_shape_uniformity",
    "marginal_adhesion", "epithelial_cell_size", "bare_nuclei",
    "bland_chromatin", "normal_nucleoli", "mitoses",
]
BASE = Path(__file__).parent


@st.cache_resource
def load_models():
    return joblib.load(BASE / "all_models.joblib")


@st.cache_data
def load_test():
    df = pd.read_csv(BASE / "test_data.csv")
    return df[FEATURES], df["malignant"]


models = load_models()
X_test, y_test = load_test()

# Models shown in the "Predict & compare" tab (all 3 are still compared in the performance tab)
PREDICT_MODELS = ["Logistic Regression", "SVM"]
pred_models = {n: models[n] for n in PREDICT_MODELS if n in models}


def best_model_name():
    """Best model by the notebook's CV rule: recall -> f1 -> roc_auc (training-set CV only)."""
    path = BASE / "cv_results.csv"
    if not path.exists():
        return None
    cv = pd.read_csv(path).set_index("Model")
    cols = [c for c in ["recall", "f1", "roc_auc"] if c in cv.columns]
    return cv.sort_values(cols, ascending=False).index[0] if cols else None


BEST = best_model_name()


def label(p):
    return "Malignant" if p == 1 else "Benign"


st.title("🔬 Breast Cancer Classification: Model Comparison")
st.warning(
    "Educational Data Mining project only. This is NOT a diagnostic tool. "
    "Do not enter real patient data or use the output for medical decisions."
)

tab1, tab2 = st.tabs(["Predict & compare", "Test-set performance"])

# ------------------------------------------------------------------
# Tab 1: predict with all models side by side
# ------------------------------------------------------------------
with tab1:
    source = st.radio(
        "Input source", ["Test-set sample", "Manual input", "Upload CSV"], horizontal=True
    )

    if BEST in pred_models:
        st.caption(f"Showing {' and '.join(pred_models)}. ⭐ = best model, chosen by cross-validation "
                   "(Recall, then F1, then ROC-AUC) before looking at the test set.")

    if source in ("Test-set sample", "Manual input"):
        row, actual = None, None
        if source == "Test-set sample":
            st.caption("Samples come from the held-out test set (never used for training).")
            idx = int(st.number_input("Sample index", 0, len(X_test) - 1, 0, step=1))
            row = X_test.iloc[[idx]]
            actual = label(y_test.iloc[idx])
            with st.expander("Show feature values"):
                st.dataframe(row.T)
        else:
            st.caption("Each feature is scored from 1 to 10 in this dataset.")
            values = {}
            cols = st.columns(3)
            for i, f in enumerate(FEATURES):
                default = int(X_test[f].median()) if X_test[f].notna().any() else 1
                values[f] = cols[i % 3].slider(f, 1, 10, default, key=f"in_{f}")
            row = pd.DataFrame([values])[FEATURES]

        if st.button("Predict"):
            cols = st.columns(len(pred_models))
            for col, (name, model) in zip(cols, pred_models.items()):
                pred = model.predict(row)[0]
                prob = model.predict_proba(row)[0, 1]
                with col:
                    st.subheader(f"⭐ {name}" if name == BEST else name)
                    (st.error if pred == 1 else st.success)(f"**{label(pred)}**")
                    m1, m2 = st.columns(2)
                    m1.metric("P(Benign)", f"{(1 - prob) * 100:.2f}%")
                    m2.metric("P(Malignant)", f"{prob * 100:.2f}%")
                    if name == BEST:
                        st.caption("⭐ Best model (selected by cross-validation)")
            if actual:
                st.info(f"Actual label: **{actual}**")
            st.caption(
                "P(Malignant) is the model's estimated probability that the sample is Malignant; "
                "P(Benign) = 100% - P(Malignant). The model predicts Malignant when P(Malignant) is above 50%. "
                "It is a model score, not a medical risk."
            )

    else:
        st.caption(
            "CSV must contain these 9 columns: " + ", ".join(FEATURES)
            + ". Missing values in bare_nuclei are handled automatically."
        )
        file = st.file_uploader("Upload CSV", type="csv")
        if file is not None:
            new_data = pd.read_csv(file)
            missing = [c for c in FEATURES if c not in new_data.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                new_data = new_data[FEATURES]
                out = pd.DataFrame(index=new_data.index)
                for name, model in pred_models.items():
                    out[f"{name} - Prediction"] = np.where(
                        model.predict(new_data) == 1, "Malignant", "Benign"
                    )
                    out[f"{name} - P(Malignant)"] = model.predict_proba(new_data)[:, 1].round(4)
                st.dataframe(out)


# ------------------------------------------------------------------
# Tab 2: held-out test-set performance
# ------------------------------------------------------------------
@st.cache_data
def evaluate(_models):
    rows, cms, rocs = [], {}, {}
    for name, model in _models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        cms[name] = cm
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        rocs[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "Specificity": tn / (tn + fp),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
            "FN": fn, "FP": fp,
        })
    return pd.DataFrame(rows).set_index("Model").round(4), cms, rocs


with tab2:
    st.caption(
        f"Held-out test set: {len(X_test)} samples. Malignant = positive class. "
        "FN = malignant sample predicted as benign (the key error here)."
    )
    results_df, cms, rocs = evaluate(models)
    st.dataframe(results_df, width="stretch")

    cv_path = BASE / "cv_results.csv"
    if cv_path.exists():
        with st.expander("Cross-validation results on the training set (used to select the final model)"):
            st.dataframe(pd.read_csv(cv_path).set_index("Model"), width="stretch")
            st.caption("The final model was chosen from this table before looking at the test set.")

    c1, c2 = st.columns([3, 2])
    with c1:
        fig, axes = plt.subplots(1, len(cms), figsize=(12, 3.8))
        for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
            ConfusionMatrixDisplay(cm, display_labels=["Benign", "Malignant"]).plot(
                ax=ax, cmap="Blues", colorbar=False
            )
            ax.set_title(f"{name}\nFN = {cm[1, 0]}, FP = {cm[0, 1]}", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
    with c2:
        fig2, ax2 = plt.subplots(figsize=(5, 4.2))
        for name, (fpr, tpr, auc) in rocs.items():
            ax2.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
        ax2.plot([0, 1], [0, 1], "k--", label="Random guess")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate (Recall)")
        ax2.set_title("ROC Curves (Malignant = positive)")
        ax2.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig2)
