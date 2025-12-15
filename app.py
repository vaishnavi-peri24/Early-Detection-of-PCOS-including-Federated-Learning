import numpy as np
np.bool = bool

import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

# ---------------- UI Styling ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to bottom right, #fff1f5, #ffe5ec);
}
[data-testid="stSidebar"] {
    background-color: #ffd6e0;
}
h1, h2, h3 {
    color: #9d0208;
}
p, li, label {
    color: #3a0a1a;
    font-size: 16px;
}
.stButton>button {
    background-color: #ff8fab;
    color: black;
    border-radius: 8px;
    font-weight: bold;
}
.stButton>button:hover {
    background-color: #ff5d8f;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Load Model & Scaler ----------------
model = joblib.load("pcos_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- GA-Selected Features ----------------
feature_names = [
    "Age (yrs)",
    "Cycle(R/I)",
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Fast food (Y/N)"
]

# ---------------- Navigation ----------------
page = st.sidebar.radio(
    "Navigation",
    ["About PCOS", "PCOS Prediction", "Explainability"]
)

# =====================================================
# ABOUT PAGE
# =====================================================
if page == "About PCOS":
    st.title("Polycystic Ovary Syndrome (PCOS)")
    st.image("ovary.png", width=380)

    st.subheader("What is PCOS?")
    st.write("""
    Polycystic Ovary Syndrome (PCOS) is a **common endocrine disorder** affecting women
    of reproductive age. It is characterized by **hormonal imbalance**, **irregular
    menstrual cycles**, and **metabolic complications**.
    """)

    st.subheader("Clinical Characteristics")
    st.markdown("""
    - Irregular or absent ovulation  
    - Excess androgen levels (hyperandrogenism)  
    - Weight gain and insulin resistance  
    - Acne, excessive hair growth, and skin darkening  
    """)

    st.subheader("Global Prevalence")
    st.write("""
    PCOS affects approximately **8–13% of women worldwide** and is one of the
    **leading causes of female infertility**. Many cases remain undiagnosed due
    to heterogeneous clinical presentation.
    """)

    st.subheader("Why Early Prediction Matters")
    st.write("""
    Early identification allows:
    - Timely lifestyle and clinical interventions  
    - Prevention of long-term complications such as diabetes and cardiovascular disease  
    - Improved reproductive and metabolic outcomes  
    """)

    st.subheader("Role of AI in PCOS Diagnosis")
    st.write("""
    Explainable Artificial Intelligence (XAI) assists clinicians by providing
    **transparent**, **interpretable**, and **data-driven** risk predictions,
    improving trust and clinical decision-making.
    """)

# =====================================================
# PREDICTION PAGE
# =====================================================
elif page == "PCOS Prediction":
    st.title("PCOS Risk Prediction")

    age = st.number_input("Age (years)", 15, 50, 25)
    cycle = st.selectbox("Cycle Regularity (0 = Regular, 1 = Irregular)", [0, 1])
    weight_gain = st.selectbox("Weight Gain (0 = No, 1 = Yes)", [0, 1])
    hair = st.selectbox("Hair Growth (0 = No, 1 = Yes)", [0, 1])
    skin = st.selectbox("Skin Darkening (0 = No, 1 = Yes)", [0, 1])
    fastfood = st.selectbox("Fast Food Intake (0 = No, 1 = Yes)", [0, 1])

    # Create DataFrame with feature names (removes scaler warning)
    input_df = pd.DataFrame(
        [[age, cycle, weight_gain, hair, skin, fastfood]],
        columns=feature_names
    )

    scaled_input = scaler.transform(input_df)

    if st.button("Predict PCOS Risk"):
        probability = model.predict_proba(scaled_input)[0][1]
        prediction = model.predict(scaled_input)[0]

        if prediction == 1:
            st.error(f"High Risk of PCOS\n\nProbability: {probability * 100:.2f}%")
        else:
            st.success(f"Low Risk of PCOS\n\nProbability: {probability * 100:.2f}%")

        st.session_state["input"] = scaled_input

# =====================================================
# EXPLAINABILITY PAGE
# =====================================================
elif page == "Explainability":
    st.title("Prediction Explainability")

    if "input" not in st.session_state:
        st.warning("Please generate a prediction first.")
    else:
        background = np.zeros((1, len(feature_names)))

        # SHAP for Logistic Regression
        explainer = shap.LinearExplainer(model, background)
        shap_values = explainer.shap_values(st.session_state["input"])

        st.subheader("Global Feature Importance (SHAP)")
        fig, ax = plt.subplots()
        shap.bar_plot(
            shap_values[0],
            feature_names=feature_names,
            show=False
        )
        st.pyplot(fig)

        # LIME as clean table (no JS rendering issues)
        st.subheader("Local Explanation (LIME)")

        lime_explainer = LimeTabularExplainer(
            training_data=background,
            feature_names=feature_names,
            class_names=["No PCOS", "PCOS"],
            mode="classification"
        )

        exp = lime_explainer.explain_instance(
            st.session_state["input"][0],
            model.predict_proba
        )

        lime_df = pd.DataFrame(
            exp.as_list(),
            columns=["Feature", "Contribution"]
        )

        st.dataframe(lime_df)
