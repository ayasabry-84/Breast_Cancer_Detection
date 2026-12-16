import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🔬")

MODEL_PATH = "breast_cancer_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = (data.target == 0).astype(int)  # Malignant = 1, Benign = 0
    return X, y, list(data.feature_names)


model = load_model()
X_all, y_all, FEATURES = load_data()

st.title("🔬 Breast Cancer Classification")
st.warning(
    "Educational Data Mining project only. This is NOT a diagnostic tool. "
    "Do not enter real patient data or use the output for medical decisions."
)


def show_result(pred, prob_malignant):
    label = "Malignant" if pred == 1 else "Benign"
    if pred == 1:
        st.error(f"Prediction: **{label}**")
    else:
        st.success(f"Prediction: **{label}**")
    c1, c2 = st.columns(2)
    c1.metric("P(Benign)", f"{(1 - prob_malignant) * 100:.2f}%")
    c2.metric("P(Malignant)", f"{prob_malignant * 100:.2f}%")


tab1, tab2, tab3 = st.tabs(["Dataset sample", "Upload CSV", "Manual input"])

# ---- Tab 1: pick a sample from the original dataset (demo) ----
with tab1:
    st.caption("Demo only: samples come from the original WDBC dataset.")
    idx = st.number_input("Sample index", 0, len(X_all) - 1, 0, step=1)
    sample = X_all.iloc[[int(idx)]]
    if st.button("Predict sample"):
        pred = model.predict(sample)[0]
        prob = model.predict_proba(sample)[0, 1]
        show_result(pred, prob)
        actual = "Malignant" if y_all.iloc[int(idx)] == 1 else "Benign"
        st.info(f"Actual label: **{actual}**")
    with st.expander("Show feature values"):
        st.dataframe(sample.T)

# ---- Tab 2: CSV upload ----
with tab2:
    st.caption("The CSV must contain all 30 feature columns with the same names.")
    file = st.file_uploader("Upload CSV", type="csv")
    if file is not None:
        new_data = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in new_data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            new_data = new_data[FEATURES]
            preds = model.predict(new_data)
            probs = model.predict_proba(new_data)[:, 1]
            out = pd.DataFrame({
                "Prediction": np.where(preds == 1, "Malignant", "Benign"),
                "P(Malignant)": probs.round(4),
            })
            st.dataframe(out)

# ---- Tab 3: manual input (defaults = dataset mean) ----
with tab3:
    st.caption("Default values are the dataset means.")
    values = {}
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        values[f] = cols[i % 3].number_input(
            f, value=float(X_all[f].mean()), format="%.4f", key=f"in_{f}"
        )
    if st.button("Predict manual input"):
        row = pd.DataFrame([values])[FEATURES]
        pred = model.predict(row)[0]
        prob = model.predict_proba(row)[0, 1]
        show_result(pred, prob)
