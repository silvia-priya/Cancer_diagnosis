import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🩺", layout="wide")


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("cancer_model.keras")
    scaler = joblib.load("scaler.pkl")
    stats = pd.read_csv("feature_stats.csv", index_col=0)
    return model, scaler, stats


model, scaler, stats = load_artifacts()
features = list(stats.index)

# ---------- session state defaults (median values) ----------
for f in features:
    if f not in st.session_state:
        st.session_state[f] = float(stats.loc[f, "median"])


def set_preset(column):
    for f in features:
        st.session_state[f] = float(stats.loc[f, column])


# ---------- header ----------
st.title("🩺 Breast Cancer Prediction (Simple Neural Network)")
st.caption(
    "Wisconsin Breast Cancer dataset | Keras model: 30 inputs → Dense(15, ReLU) → Dense(1, Sigmoid). "
    "For learning purposes only, not for medical use."
)

# ---------- presets ----------
st.subheader("1. Enter the tumour measurements")
c1, c2, c3 = st.columns(3)
c1.button("Load typical Benign example", on_click=set_preset, args=("benign_mean",))
c2.button("Load typical Malignant example", on_click=set_preset, args=("malignant_mean",))
c3.button("Reset to median values", on_click=set_preset, args=("median",))

# ---------- inputs grouped in tabs ----------
groups = {
    "Mean values": [f for f in features if f.endswith("_mean")],
    "Standard error": [f for f in features if f.endswith("_se")],
    "Worst values": [f for f in features if f.endswith("_worst")],
}

tabs = st.tabs(list(groups.keys()))
for tab, cols in zip(tabs, groups.values()):
    with tab:
        left, right = st.columns(2)
        for i, f in enumerate(cols):
            lo, hi = float(stats.loc[f, "min"]), float(stats.loc[f, "max"])
            with (left if i % 2 == 0 else right):
                st.slider(
                    f,
                    min_value=lo,
                    max_value=hi,
                    step=(hi - lo) / 200,
                    format="%.4f",
                    key=f,
                )

# ---------- prediction ----------
st.subheader("2. Prediction")
if st.button("Predict", type="primary"):
    row = pd.DataFrame([[st.session_state[f] for f in features]], columns=features)
    scaled = scaler.transform(row)
    prob = float(model.predict(scaled, verbose=0)[0][0])

    label = "Malignant" if prob > 0.5 else "Benign"
    colour = "🔴" if prob > 0.5 else "🟢"

    m1, m2 = st.columns(2)
    m1.metric("Prediction", f"{colour} {label}")
    m2.metric("Probability of malignant", f"{prob:.2%}")
    st.progress(min(max(prob, 0.0), 1.0))

    if 0.4 < prob < 0.6:
        st.warning("The model is uncertain about this input (probability close to 0.5).")
else:
    st.info("Set the values above, or load an example, then click **Predict**.")
